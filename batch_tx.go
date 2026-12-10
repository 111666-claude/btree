// Copyright 2026 Google Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//go:build go1.18
// +build go1.18

package btree

import (
	"context"
	"errors"
	"fmt"
)

// This file adds transactional batch mutations to BTreeG.
//
// A batch never mutates the tree it was created from.  Begin (or Batch /
// NewBatch) captures the current root with a fresh copy-on-write context and
// applies every Set/Delete to a private working tree that shares the
// unchanged nodes of the current tree.  Because all modified nodes are
// copy-on-write copies, the published tree is not touched until Commit
// atomically swaps in the new root.  Consequently:
//
//   - a callback returning an error, a panicking callback, a canceled
//     context, or an explicit Rollback leaves the original tree exactly as
//     it was;
//   - snapshots taken with Clone/Snapshot (or readers still traversing an
//     old root) keep observing the old key set after later commits;
//   - committing is a single publication of the new root/length/context.
//
// Batch handles and callback transactions are not safe for concurrent use by
// multiple goroutines; as with the rest of BTreeG, only one writer may use a
// given tree or batch at a time.  Snapshots (Clone/Snapshot) are the
// concurrency mechanism: a snapshot and the original tree may be used
// concurrently after the snapshot is taken.

// ErrBatchClosed is returned by Commit when the batch has already been
// committed or rolled back.
var ErrBatchClosed = errors.New("btree: batch already committed or rolled back")

// BatchOpKind selects the operation carried by a BatchOpG.
type BatchOpKind uint8

const (
	// BatchSet inserts or replaces an item (key and value are the same T,
	// ordered by the tree's LessFunc).
	BatchSet BatchOpKind = iota
	// BatchDelete removes the item equal to the operation's Item (used as a
	// key).
	BatchDelete
)

// BatchOpG is one atomic operation in an ApplyBatch call.  For BatchSet the
// Item is the value to store; for BatchDelete it is the key to remove.
type BatchOpG[T any] struct {
	Kind BatchOpKind
	Item T
}

// NewSetBatchOp returns a BatchOpG that inserts or replaces item.
func NewSetBatchOp[T any](item T) BatchOpG[T] {
	return BatchOpG[T]{Kind: BatchSet, Item: item}
}

// NewDeleteBatchOp returns a BatchOpG that deletes key.
func NewDeleteBatchOp[T any](key T) BatchOpG[T] {
	return BatchOpG[T]{Kind: BatchDelete, Item: key}
}

// BatchG is a transactional, atomic batch of mutations against a BTreeG.
//
// Mutations are applied to a private copy-on-write working tree, so they are
// visible through the batch's own Get/Has/Len (read-your-writes) but are not
// visible through the originating tree until Commit succeeds.  A BatchG must
// be finalized with Commit or Rollback; the callback helpers BatchUpdate and
// Transaction do this automatically.
type BatchG[T any] struct {
	tree   *BTreeG[T]
	work   *BTreeG[T]
	ctx    context.Context
	closed bool
	// abort is a sticky failure (a canceled context or Abort) that prevents
	// Commit from publishing.
	abort error
	// mutations counts applied Set/Delete calls, including no-op deletes.
	mutations int
}

// Context returns the context attached to the batch (context.Background when
// the batch was created without one).
func (b *BatchG[T]) Context() context.Context {
	return b.ctx
}

// Err returns the sticky abort error recorded for the batch, if any
// (typically context.Canceled or context.DeadlineExceeded).
func (b *BatchG[T]) Err() error {
	return b.abort
}

// Closed reports whether Commit or Rollback has already finalized the batch.
func (b *BatchG[T]) Closed() bool {
	return b.closed
}

// Mutations returns the number of Set/Delete operations applied to the
// batch's working tree.
func (b *BatchG[T]) Mutations() int {
	return b.mutations
}

// Abort marks the batch as failed with err.  Subsequent Commit calls return
// err and discard the working tree without publishing.  Passing nil clears
// the sticky abort (the context is still checked at Commit).
func (b *BatchG[T]) Abort(err error) {
	b.abort = err
}

// ready checks the batch state before a mutation.  It records a sticky abort
// for a canceled context or a closed handle and reports whether the mutation
// may proceed.
func (b *BatchG[T]) ready() bool {
	if b.closed {
		if b.abort == nil {
			b.abort = ErrBatchClosed
		}
		return false
	}
	if b.abort != nil {
		return false
	}
	if err := b.ctx.Err(); err != nil {
		b.abort = err
		return false
	}
	return true
}

// Set inserts item into the batch's working tree, replacing an equal item if
// present.  It returns the previous equal item and true when a replacement
// happened, mirroring BTreeG.ReplaceOrInsert.  If the batch is canceled,
// closed, or aborted, the operation is a no-op and the failure is recorded
// in Err; Commit will then refuse to publish.
func (b *BatchG[T]) Set(item T) (old T, replaced bool) {
	if !b.ready() {
		return
	}
	b.mutations++
	return b.work.ReplaceOrInsert(item)
}

// ReplaceOrInsert is an alias for Set, matching the BTreeG method name.
func (b *BatchG[T]) ReplaceOrInsert(item T) (T, bool) {
	return b.Set(item)
}

// Delete removes the item equal to key from the batch's working tree.  It
// returns the removed item and true when it was present, mirroring
// BTreeG.Delete.  Cancellation/closure behavior matches Set.
func (b *BatchG[T]) Delete(key T) (removed T, found bool) {
	if !b.ready() {
		return
	}
	b.mutations++
	return b.work.Delete(key)
}

// Get looks up key in the batch's working tree, including mutations not yet
// committed (read-your-writes).
func (b *BatchG[T]) Get(key T) (T, bool) {
	if b.work == nil {
		var zero T
		return zero, false
	}
	return b.work.Get(key)
}

// Has reports whether key is present in the batch's working tree.
func (b *BatchG[T]) Has(key T) bool {
	_, ok := b.Get(key)
	return ok
}

// Min returns the smallest item in the batch's working tree.
func (b *BatchG[T]) Min() (T, bool) {
	if b.work == nil {
		var zero T
		return zero, false
	}
	return b.work.Min()
}

// Max returns the largest item in the batch's working tree.
func (b *BatchG[T]) Max() (T, bool) {
	if b.work == nil {
		var zero T
		return zero, false
	}
	return b.work.Max()
}

// Len returns the number of items in the batch's working tree.
func (b *BatchG[T]) Len() int {
	if b.work == nil {
		return 0
	}
	return b.work.Len()
}

// Commit atomically publishes the batch's working tree as the tree's current
// state.  It returns nil on success.  If the batch was already finalized it
// returns ErrBatchClosed; if the context was canceled or Abort was called,
// the working tree is discarded and the abort error is returned and nothing
// is published.
//
// Commit is the only point at which the originating BTreeG's root changes.
// The publication is serialized against Clone/Snapshot captures.
func (b *BatchG[T]) Commit() error {
	if b.closed {
		return ErrBatchClosed
	}
	b.closed = true
	if b.abort != nil {
		b.discard()
		return b.abort
	}
	if err := b.ctx.Err(); err != nil {
		b.discard()
		return err
	}
	t := b.tree
	t.mu.Lock()
	t.root = b.work.root
	t.length = b.work.length
	t.cow = b.work.cow
	t.mu.Unlock()
	// The node graph is now owned by t; only the small working-tree wrapper
	// is dropped here.
	b.work = nil
	return nil
}

// Rollback discards the batch's working tree without publishing anything.
// It is idempotent and safe to call after a failed Commit or from a deferred
// cleanup.
func (b *BatchG[T]) Rollback() {
	if b.closed {
		return
	}
	b.closed = true
	b.discard()
}

func (b *BatchG[T]) discard() {
	// Dropping the private working BTreeG releases the copy-on-write node
	// graph (apart from nodes recycled into the shared free list, which are
	// safe to reuse because they are private copies never reachable from any
	// published tree or snapshot).
	b.work = nil
}

// newBatch captures the tree's current publication state under the
// publication lock and builds a private working tree with a fresh
// copy-on-write context.  Unlike Clone, it does not reassign t.cow, so
// beginning a batch never mutates the originating tree.
func (t *BTreeG[T]) newBatch(ctx context.Context) *BatchG[T] {
	if ctx == nil {
		ctx = context.Background()
	}
	t.mu.RLock()
	cow := *t.cow
	work := &BTreeG[T]{
		degree: t.degree,
		length: t.length,
		root:   t.root,
		cow:    &cow,
	}
	t.mu.RUnlock()
	return &BatchG[T]{tree: t, work: work, ctx: ctx}
}

// Batch begins a transactional batch against t.  Mutate the returned
// *BatchG with Set/Delete and then call Commit (or Rollback).  Most callers
// should prefer BatchUpdate, which runs a callback and finalizes the batch
// automatically with error, panic, and cancellation handling.
func (t *BTreeG[T]) Batch() *BatchG[T] {
	return t.newBatch(context.Background())
}

// NewBatch is the constructor-style alias for Batch.
func (t *BTreeG[T]) NewBatch() *BatchG[T] {
	return t.Batch()
}

// Begin begins a transactional batch; it is the transaction-named alias
// for Batch and returns the same *BatchG handle.
func (t *BTreeG[T]) Begin() *BatchG[T] {
	return t.Batch()
}

// BatchContext begins a batch bound to ctx.  Mutation methods and Commit
// observe ctx cancellation; the callback helper BatchUpdateContext is the
// usual way to use it.
func (t *BTreeG[T]) BatchContext(ctx context.Context) *BatchG[T] {
	return t.newBatch(ctx)
}

// BeginContext is the context-aware transaction-named alias for BatchContext.
func (t *BTreeG[T]) BeginContext(ctx context.Context) *BatchG[T] {
	return t.newBatch(ctx)
}

// BatchUpdate runs fn inside a transactional batch and commits if fn returns
// nil.  If fn returns an error, the batch is rolled back and that error is
// returned with the tree unchanged.  If fn panics, the batch is rolled back
// and the panic is re-raised after rollback, so recover-based callers still
// observe the original panic while the tree is guaranteed untouched.
func (t *BTreeG[T]) BatchUpdate(fn func(*BatchG[T]) error) error {
	return t.BatchUpdateContext(context.Background(), fn)
}

// BatchUpdateContext is BatchUpdate with an explicit context.  A canceled
// context aborts the transaction before the callback runs, after the
// callback returns (when the callback canceled it and returned nil), or at
// Commit; in every case nothing is published and the context error is
// returned.  Panics are rolled back and re-raised as in BatchUpdate.
func (t *BTreeG[T]) BatchUpdateContext(ctx context.Context, fn func(*BatchG[T]) error) (err error) {
	if ctx == nil {
		ctx = context.Background()
	}
	b := t.newBatch(ctx)
	defer func() {
		if r := recover(); r != nil {
			b.Rollback()
			panic(r)
		}
	}()
	if err = ctx.Err(); err != nil {
		b.Rollback()
		return err
	}
	if err = fn(b); err != nil {
		b.Rollback()
		return err
	}
	if err = ctx.Err(); err != nil {
		b.Rollback()
		return err
	}
	return b.Commit()
}

// Update is an alias for BatchUpdate (common key-value store naming).
func (t *BTreeG[T]) Update(fn func(*BatchG[T]) error) error {
	return t.BatchUpdate(fn)
}

// UpdateContext is an alias for BatchUpdateContext.
func (t *BTreeG[T]) UpdateContext(ctx context.Context, fn func(*BatchG[T]) error) error {
	return t.BatchUpdateContext(ctx, fn)
}

// Transaction runs fn inside a transactional batch.  Semantics match
// BatchUpdate; it is provided for callers that prefer transaction naming.
func (t *BTreeG[T]) Transaction(fn func(*BatchG[T]) error) error {
	return t.BatchUpdate(fn)
}

// TransactionContext is the context-aware form of Transaction.
func (t *BTreeG[T]) TransactionContext(ctx context.Context, fn func(*BatchG[T]) error) error {
	return t.BatchUpdateContext(ctx, fn)
}

// ApplyBatch applies ops as a single atomic transaction in slice order.
// Duplicate keys and interleaved set/delete operations follow last-write
// semantics exactly as if the operations were applied sequentially to the
// tree.  If any operation fails or the context is canceled, no change is
// published.
func (t *BTreeG[T]) ApplyBatch(ops []BatchOpG[T]) error {
	return t.ApplyBatchContext(context.Background(), ops)
}

// ApplyBatchContext is ApplyBatch with cancellation support.
func (t *BTreeG[T]) ApplyBatchContext(ctx context.Context, ops []BatchOpG[T]) error {
	if ctx == nil {
		ctx = context.Background()
	}
	b := t.newBatch(ctx)
	for i := range ops {
		if err := ctx.Err(); err != nil {
			b.Rollback()
			return err
		}
		switch ops[i].Kind {
		case BatchSet:
			b.Set(ops[i].Item)
		case BatchDelete:
			b.Delete(ops[i].Item)
		default:
			b.Rollback()
			return fmt.Errorf("btree: unknown batch operation kind %d at index %d", ops[i].Kind, i)
		}
		if b.abort != nil {
			b.Rollback()
			return b.abort
		}
	}
	return b.Commit()
}

// BatchSet atomically inserts or replaces all items as one transaction.
func (t *BTreeG[T]) BatchSet(items ...T) error {
	b := t.Batch()
	for _, item := range items {
		b.Set(item)
	}
	return b.Commit()
}

// BatchDelete atomically deletes all keys as one transaction.  Missing keys
// are ignored, matching repeated Delete calls.
func (t *BTreeG[T]) BatchDelete(keys ...T) error {
	b := t.Batch()
	for _, key := range keys {
		b.Delete(key)
	}
	return b.Commit()
}

// Batch is the transactional batch type for the Item-based BTree.  It is an
// alias of BatchG[Item], so all BatchG methods apply unchanged.
type Batch = BatchG[Item]

// Tx is the transaction-named alias for the Item-based batch.
type Tx = BatchG[Item]

// BatchOp is one operation in an Item-based ApplyBatch call.
type BatchOp = BatchOpG[Item]

// Batch begins a transactional batch on the Item-based BTree.
func (t *BTree) Batch() *Batch {
	return (*BTreeG[Item])(t).Batch()
}

// NewBatch is the constructor-style alias for BTree.Batch.
func (t *BTree) NewBatch() *Batch {
	return (*BTreeG[Item])(t).NewBatch()
}

// Begin begins a transaction on the Item-based BTree.
func (t *BTree) Begin() *Tx {
	return (*BTreeG[Item])(t).Begin()
}

// BatchContext begins a context-bound batch on the Item-based BTree.
func (t *BTree) BatchContext(ctx context.Context) *Batch {
	return (*BTreeG[Item])(t).BatchContext(ctx)
}

// BeginContext begins a context-bound transaction on the Item-based BTree.
func (t *BTree) BeginContext(ctx context.Context) *Tx {
	return (*BTreeG[Item])(t).BeginContext(ctx)
}

// BatchUpdate runs fn in a transaction on the Item-based BTree.
func (t *BTree) BatchUpdate(fn func(*Batch) error) error {
	return (*BTreeG[Item])(t).BatchUpdate(fn)
}

// BatchUpdateContext runs fn in a context-bound transaction on the Item-based BTree.
func (t *BTree) BatchUpdateContext(ctx context.Context, fn func(*Batch) error) error {
	return (*BTreeG[Item])(t).BatchUpdateContext(ctx, fn)
}

// Update is an alias for BTree.BatchUpdate.
func (t *BTree) Update(fn func(*Batch) error) error {
	return (*BTreeG[Item])(t).Update(fn)
}

// UpdateContext is an alias for BTree.BatchUpdateContext.
func (t *BTree) UpdateContext(ctx context.Context, fn func(*Batch) error) error {
	return (*BTreeG[Item])(t).UpdateContext(ctx, fn)
}

// Transaction runs fn in a transaction on the Item-based BTree.
func (t *BTree) Transaction(fn func(*Tx) error) error {
	return (*BTreeG[Item])(t).Transaction(fn)
}

// TransactionContext runs fn in a context-bound transaction on the Item-based BTree.
func (t *BTree) TransactionContext(ctx context.Context, fn func(*Tx) error) error {
	return (*BTreeG[Item])(t).TransactionContext(ctx, fn)
}

// ApplyBatch applies ops as one atomic transaction on the Item-based BTree.
func (t *BTree) ApplyBatch(ops []BatchOp) error {
	return (*BTreeG[Item])(t).ApplyBatch(ops)
}

// ApplyBatchContext applies ops as one context-bound atomic transaction on the Item-based BTree.
func (t *BTree) ApplyBatchContext(ctx context.Context, ops []BatchOp) error {
	return (*BTreeG[Item])(t).ApplyBatchContext(ctx, ops)
}

// BatchSet atomically inserts or replaces all Items as one transaction.
func (t *BTree) BatchSet(items ...Item) error {
	return (*BTreeG[Item])(t).BatchSet(items...)
}

// BatchDelete atomically deletes all keys as one transaction.
func (t *BTree) BatchDelete(keys ...Item) error {
	return (*BTreeG[Item])(t).BatchDelete(keys...)
}

// Snapshot returns a lazy point-in-time clone of the Item-based BTree; see
// BTreeG.Snapshot for the isolation semantics.
func (t *BTree) Snapshot() *BTree {
	return t.Clone()
}

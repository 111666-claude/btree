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
	"math/rand"
	"reflect"
	"sort"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// batchTestOp is a deterministic mixed mutation used by the differential
// tests.  kind 0 = insert a brand-new key, 1 = replace an existing key,
// 2 = delete an existing key.  key is the absolute tree key for all kinds.
type batchTestOp struct {
	kind int
	key  int
}

func genBatchOps(n, m int, seed int64) []batchTestOp {
	r := rand.New(rand.NewSource(seed))
	ops := make([]batchTestOp, m)
	nIns, nUpd := m/3, m/3
	i := 0
	for ; i < nIns; i++ {
		ops[i] = batchTestOp{0, n + i}
	}
	for ; i < nIns+nUpd; i++ {
		ops[i] = batchTestOp{1, r.Intn(n)}
	}
	for ; i < m; i++ {
		ops[i] = batchTestOp{2, r.Intn(n)}
	}
	r.Shuffle(m, func(a, b int) { ops[a], ops[b] = ops[b], ops[a] })
	return ops
}

// applyOpsModel applies ops to an independent key set (the "expected tree").
func applyOpsModel(model map[int]struct{}, ops []batchTestOp) {
	for _, op := range ops {
		switch op.kind {
		case 0, 1:
			model[op.key] = struct{}{}
		case 2:
			delete(model, op.key)
		}
	}
}

func modelKeys(model map[int]struct{}) []int {
	out := make([]int, 0, len(model))
	for k := range model {
		out = append(out, k)
	}
	sort.Ints(out)
	return out
}

func applyOpsViaCallback(tr *BTreeG[int], ops []batchTestOp) error {
	return tr.BatchUpdate(func(b *BatchG[int]) error {
		for _, op := range ops {
			switch op.kind {
			case 0, 1:
				b.Set(op.key)
			case 2:
				b.Delete(op.key)
			}
		}
		return nil
	})
}

func applyOpsViaHandle(tr *BTreeG[int], ops []batchTestOp) error {
	b := tr.Batch()
	for _, op := range ops {
		switch op.kind {
		case 0, 1:
			b.Set(op.key)
		case 2:
			b.Delete(op.key)
		}
	}
	return b.Commit()
}

func applyOpsViaSlice(tr *BTreeG[int], ops []batchTestOp) error {
	bops := make([]BatchOpG[int], len(ops))
	for i, op := range ops {
		if op.kind == 2 {
			bops[i] = NewDeleteBatchOp(op.key)
		} else {
			bops[i] = NewSetBatchOp(op.key)
		}
	}
	return tr.ApplyBatch(bops)
}

func assertTreeEqualsModel(t *testing.T, tr *BTreeG[int], model map[int]struct{}, label string) {
	t.Helper()
	want := modelKeys(model)
	got := intAll(tr)
	if !reflect.DeepEqual(got, want) {
		if len(got) != len(want) {
			t.Fatalf("%s: length mismatch: got %d want %d", label, len(got), len(want))
		}
		for i := 0; i < len(want); i++ {
			if got[i] != want[i] {
				t.Fatalf("%s: order/key mismatch at %d: got %d want %d (gotLen=%d wantLen=%d)",
					label, i, got[i], want[i], len(got), len(want))
			}
		}
		t.Fatalf("%s: sequences differ", label)
	}
	rev := intAllRev(tr)
	wantRev := append([]int(nil), want...)
	for i, j := 0, len(wantRev)-1; i < j; i, j = i+1, j-1 {
		wantRev[i], wantRev[j] = wantRev[j], wantRev[i]
	}
	if !reflect.DeepEqual(rev, wantRev) {
		t.Fatalf("%s: reverse traversal mismatch", label)
	}
	if tr.Len() != len(want) {
		t.Fatalf("%s: Len()=%d want %d", label, tr.Len(), len(want))
	}
}

func TestBatchCommitMatchesIndependentTree(t *testing.T) {
	for _, degree := range []int{2, 3, 8, 32} {
		for _, seed := range []int64{1, 2, 3} {
			const n, m = 4000, 6000
			base := rand.New(rand.NewSource(seed))
			tr := NewOrderedG[int](degree)
			perm := base.Perm(n)
			for _, k := range perm {
				tr.ReplaceOrInsert(k)
			}
			model := make(map[int]struct{}, n)
			for k := 0; k < n; k++ {
				model[k] = struct{}{}
			}
			ops := genBatchOps(n, m, seed+100)
			applyOpsModel(model, ops)

			if err := applyOpsViaCallback(tr, ops); err != nil {
				t.Fatalf("degree=%d seed=%d callback batch: %v", degree, seed, err)
			}
			assertTreeEqualsModel(t, tr, model, fmt.Sprintf("callback d=%d s=%d", degree, seed))

			// The same operation stream through the handle and slice APIs on
			// fresh identical trees must converge to the same expected tree.
			tr2 := NewOrderedG[int](degree)
			for _, k := range perm {
				tr2.ReplaceOrInsert(k)
			}
			if err := applyOpsViaHandle(tr2, ops); err != nil {
				t.Fatalf("handle batch: %v", err)
			}
			assertTreeEqualsModel(t, tr2, model, fmt.Sprintf("handle d=%d s=%d", degree, seed))

			tr3 := NewOrderedG[int](degree)
			for _, k := range perm {
				tr3.ReplaceOrInsert(k)
			}
			if err := applyOpsViaSlice(tr3, ops); err != nil {
				t.Fatalf("slice batch: %v", err)
			}
			assertTreeEqualsModel(t, tr3, model, fmt.Sprintf("slice d=%d s=%d", degree, seed))
		}
	}
}

func TestBatchDuplicateKeysLastWriteWins(t *testing.T) {
	type kv struct {
		k int
		v string
	}
	less := func(a, b kv) bool { return a.k < b.k }
	tr := NewG[kv](4, less)
	tr.ReplaceOrInsert(kv{1, "one"})
	err := tr.ApplyBatch([]BatchOpG[kv]{
		NewSetBatchOp(kv{5, "a"}),
		NewSetBatchOp(kv{5, "b"}),
		NewDeleteBatchOp(kv{5, ""}),
		NewSetBatchOp(kv{5, "c"}),
		NewSetBatchOp(kv{1, "updated"}),
	})
	if err != nil {
		t.Fatal(err)
	}
	if got, ok := tr.Get(kv{5, ""}); !ok || got.v != "c" {
		t.Fatalf("key 5 = %+v ok=%v, want {5 c}", got, ok)
	}
	if got, ok := tr.Get(kv{1, ""}); !ok || got.v != "updated" {
		t.Fatalf("key 1 = %+v ok=%v, want updated", got, ok)
	}
	if tr.Len() != 2 {
		t.Fatalf("Len=%d want 2", tr.Len())
	}
}

func TestBatchUnknownOpKindRejected(t *testing.T) {
	tr := NewOrderedG[int](4)
	for i := 0; i < 10; i++ {
		tr.ReplaceOrInsert(i)
	}
	want := intAll(tr)
	err := tr.ApplyBatch([]BatchOpG[int]{{Kind: BatchOpKind(99), Item: 1}})
	if err == nil {
		t.Fatal("expected error for unknown op kind")
	}
	if got := intAll(tr); !reflect.DeepEqual(got, want) {
		t.Fatalf("tree changed after rejected op: got %v want %v", got, want)
	}
}

func TestBatchErrorRollback(t *testing.T) {
	tr := NewOrderedG[int](8)
	for i := 0; i < 1000; i++ {
		tr.ReplaceOrInsert(i)
	}
	want := intAll(tr)
	boom := errors.New("callback boom")

	err := tr.BatchUpdate(func(b *BatchG[int]) error {
		b.Set(99999)
		b.Set(1) // replace
		b.Delete(0)
		b.Delete(500)
		return boom
	})
	if !errors.Is(err, boom) {
		t.Fatalf("err=%v want %v", err, boom)
	}
	if got := intAll(tr); !reflect.DeepEqual(got, want) {
		t.Fatalf("tree mutated after callback error:\n got %v\nwant %v", got[:10], want[:10])
	}
	if tr.Len() != len(want) {
		t.Fatalf("Len=%d want %d", tr.Len(), len(want))
	}
	if tr.Has(99999) {
		t.Fatal("inserted key leaked after rollback")
	}
	if !tr.Has(0) || !tr.Has(500) {
		t.Fatal("rolled-back deletions were not restored")
	}
	if v, ok := tr.Get(1); !ok || v != 1 {
		t.Fatalf("replaced key not restored: %v %v", v, ok)
	}

	// The Update/Transaction aliases share the same rollback contract.
	err = tr.Transaction(func(b *BatchG[int]) error {
		b.Set(123456)
		return errors.New("another failure")
	})
	if err == nil || !tr.Has(1) || tr.Has(123456) {
		t.Fatalf("Transaction rollback broken: err=%v has1=%v hasNew=%v", err, tr.Has(1), tr.Has(123456))
	}
}

func TestBatchPanicRollback(t *testing.T) {
	tr := NewOrderedG[int](8)
	for i := 0; i < 1000; i++ {
		tr.ReplaceOrInsert(i)
	}
	want := intAll(tr)

	assertPanicAndRollback := func(fn func()) (recovered any) {
		defer func() {
			recovered = recover()
			if recovered == nil {
				t.Fatal("expected panic to propagate")
			}
			if got := intAll(tr); !reflect.DeepEqual(got, want) {
				t.Fatalf("tree mutated after panic rollback")
			}
			if tr.Has(77777) || !tr.Has(0) {
				t.Fatalf("panic rollback state wrong: hasNew=%v has0=%v", tr.Has(77777), tr.Has(0))
			}
		}()
		fn()
		return
	}

	rec := assertPanicAndRollback(func() {
		_ = tr.BatchUpdate(func(b *BatchG[int]) error {
			b.Set(77777)
			b.Delete(0)
			panic("kaboom")
		})
	})
	if fmt.Sprint(rec) != "kaboom" {
		t.Fatalf("panic value = %v, want kaboom", rec)
	}
}

func TestBatchCancellation(t *testing.T) {
	tr := NewOrderedG[int](8)
	for i := 0; i < 1000; i++ {
		tr.ReplaceOrInsert(i)
	}
	want := intAll(tr)

	// Already-canceled context: callback must not run and nothing publishes.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	callbackRan := false
	err := tr.BatchUpdateContext(ctx, func(b *BatchG[int]) error {
		callbackRan = true
		b.Set(1)
		return nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v want context.Canceled", err)
	}
	if callbackRan {
		t.Fatal("callback ran for already-canceled context")
	}
	if got := intAll(tr); !reflect.DeepEqual(got, want) {
		t.Fatal("tree changed after pre-canceled batch")
	}

	// Cancellation requested inside the callback after mutations: rollback.
	ctx2, cancel2 := context.WithCancel(context.Background())
	err = tr.BatchUpdateContext(ctx2, func(b *BatchG[int]) error {
		b.Set(88888)
		b.Delete(1)
		cancel2()
		b.Set(88889)
		return nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("mid-callback err=%v want context.Canceled", err)
	}
	if got := intAll(tr); !reflect.DeepEqual(got, want) {
		t.Fatal("tree changed after mid-callback cancellation")
	}

	// Handle-style batch bound to a canceled context: Commit refuses.
	ctx3, cancel3 := context.WithCancel(context.Background())
	cancel3()
	b := tr.BatchContext(ctx3)
	b.Set(999001)
	if err := b.Commit(); !errors.Is(err, context.Canceled) {
		t.Fatalf("Commit err=%v want Canceled", err)
	}
	if tr.Has(999001) {
		t.Fatal("canceled handle published")
	}
	if err := b.Commit(); !errors.Is(err, ErrBatchClosed) {
		t.Fatalf("second Commit err=%v want ErrBatchClosed", err)
	}

	// Deadline exceeded behaves the same.
	ctx4, cancel4 := context.WithTimeout(context.Background(), time.Nanosecond)
	defer cancel4()
	time.Sleep(time.Millisecond)
	err = tr.ApplyBatchContext(ctx4, []BatchOpG[int]{NewSetBatchOp[int](420000)})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("deadline err=%v want DeadlineExceeded", err)
	}
	if tr.Has(420000) {
		t.Fatal("deadline-exceeded batch published")
	}
}

func TestBatchHandleLifecycleAndReadYourWrites(t *testing.T) {
	tr := NewOrderedG[int](4)
	for i := 0; i < 10; i++ {
		tr.ReplaceOrInsert(i)
	}
	b := tr.Batch()
	if b.Closed() {
		t.Fatal("new batch reported closed")
	}
	if _, ok := b.Set(10); ok {
		t.Fatal("Set of new key reported replacement")
	}
	if old, replaced := b.Set(1); !replaced || old != 1 {
		t.Fatalf("replace Set = (%v,%v), want (1,true)", old, replaced)
	}
	if !b.Has(10) {
		t.Fatal("read-your-writes Set not visible via Has")
	}
	if v, ok := b.Get(1); !ok || v != 1 {
		t.Fatalf("batch Get(1)=%v,%v", v, ok)
	}
	if b.Len() != 11 {
		t.Fatalf("batch Len=%d want 11", b.Len())
	}
	if min, ok := b.Min(); !ok || min != 0 {
		t.Fatalf("batch Min=%v,%v", min, ok)
	}
	if max, ok := b.Max(); !ok || max != 10 {
		t.Fatalf("batch Max=%v,%v", max, ok)
	}
	if removed, ok := b.Delete(10); !ok || removed != 10 {
		t.Fatalf("batch Delete(10)=%v,%v", removed, ok)
	}
	if b.Has(10) {
		t.Fatal("batch delete not visible")
	}
	if err := b.Commit(); err != nil {
		t.Fatal(err)
	}
	if !b.Closed() {
		t.Fatal("batch not closed after Commit")
	}
	if tr.Len() != 10 || !tr.Has(1) || tr.Has(10) {
		t.Fatalf("committed tree wrong: len=%d has1=%v has10=%v", tr.Len(), tr.Has(1), tr.Has(10))
	}
	if err := b.Commit(); !errors.Is(err, ErrBatchClosed) {
		t.Fatalf("re-commit err=%v want ErrBatchClosed", err)
	}

	// Rollback discards and finalizes.
	b2 := tr.NewBatch()
	b2.Set(12345)
	b2.Rollback()
	if !b2.Closed() {
		t.Fatal("Rollback did not close batch")
	}
	if err := b2.Commit(); !errors.Is(err, ErrBatchClosed) {
		t.Fatalf("commit after rollback err=%v", err)
	}
	if tr.Has(12345) {
		t.Fatal("rolled-back batch leaked")
	}
	b2.Rollback() // idempotent
}

func TestBatchSetDeleteVariadic(t *testing.T) {
	tr := NewOrderedG[int](8)
	if err := tr.BatchSet(1, 2, 3); err != nil {
		t.Fatal(err)
	}
	if tr.Len() != 3 {
		t.Fatalf("Len=%d", tr.Len())
	}
	if err := tr.BatchDelete(1, 3, 999); err != nil {
		t.Fatal(err)
	}
	want := []int{2}
	if got := intAll(tr); !reflect.DeepEqual(got, want) {
		t.Fatalf("after variadic delete got %v want %v", got, want)
	}
}

func TestBatchItemAPI(t *testing.T) {
	tr := New(8)
	snap := tr.Snapshot()
	if snap == nil {
		t.Fatal("Snapshot returned nil")
	}
	err := tr.BatchUpdate(func(b *Batch) error {
		b.Set(Int(1))
		b.Set(Int(2))
		b.Set(Int(2)) // replace
		b.Delete(Int(1))
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := tr.Get(Int(2)); got != Int(2) {
		t.Fatalf("Get(2)=%v", got)
	}
	if tr.Has(Int(1)) {
		t.Fatal("Delete via Item batch failed")
	}
	if tr.Len() != 1 {
		t.Fatalf("Len=%d want 1", tr.Len())
	}
	// The pre-commit snapshot still sees the empty original tree.
	if snap.Len() != 0 {
		t.Fatalf("old snapshot Len=%d want 0", snap.Len())
	}

	err = tr.ApplyBatch([]BatchOp{
		NewSetBatchOp[Item](Int(10)),
		NewDeleteBatchOp[Item](Int(2)),
	})
	if err != nil {
		t.Fatal(err)
	}
	if tr.Len() != 1 || !tr.Has(Int(10)) || tr.Has(Int(2)) {
		t.Fatalf("Item ApplyBatch wrong: len=%d", tr.Len())
	}

	if err := tr.BatchSet(Int(20), Int(21)); err != nil {
		t.Fatal(err)
	}
	if err := tr.BatchDelete(Int(10)); err != nil {
		t.Fatal(err)
	}
	if tr.Len() != 2 || !tr.Has(Int(20)) || !tr.Has(Int(21)) {
		t.Fatalf("Item variadic batch wrong: len=%d", tr.Len())
	}

	// Transaction alias on the Item tree.
	err = tr.Transaction(func(tx *Tx) error {
		tx.Set(Int(30))
		return nil
	})
	if err != nil || !tr.Has(Int(30)) {
		t.Fatalf("Item Transaction failed: err=%v has30=%v", err, tr.Has(Int(30)))
	}
}

// TestBatchSnapshotLifecycleConcurrency is the gate-3 scenario at medium
// scale: two long-lived snapshots with concurrent readers, a concurrent
// snapshot taker, and many consecutive commits.  Old snapshots must keep
// observing the original key set.  Run with -race to validate publication
// locking.
func TestBatchSnapshotLifecycleConcurrency(t *testing.T) {
	const n = 200_000
	const batches = 24
	const opsPerBatch = 4000

	tr := NewOrderedG[int](32)
	for i := 0; i < n; i++ {
		tr.ReplaceOrInsert(i)
	}
	original := intAll(tr)
	originalSum := 0
	for _, v := range original {
		originalSum += v
	}

	snap1 := tr.Snapshot()
	snap2 := tr.Clone()

	var readerMismatch int64
	var readerPasses int64
	var wg sync.WaitGroup
	stop := make(chan struct{})

	readSnapshot := func(s *BTreeG[int], name string) {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
			}
			count, sum, prev := 0, 0, -1
			ok := true
			s.Ascend(func(v int) bool {
				if v <= prev {
					ok = false
				}
				prev = v
				count++
				sum += v
				return true
			})
			atomic.AddInt64(&readerPasses, 1)
			if !ok || count != n || sum != originalSum {
				atomic.AddInt64(&readerMismatch, 1)
				t.Errorf("%s: snapshot reader saw changed tree: ok=%v count=%d sum=%d want count=%d sum=%d",
					name, ok, count, sum, n, originalSum)
				return
			}
		}
	}
	wg.Add(2)
	go readSnapshot(snap1, "snap1")
	go readSnapshot(snap2, "snap2")

	// Concurrent snapshot captures while commits publish (exercises the
	// publication mutex and COW isolation).
	var snapTakerWg sync.WaitGroup
	snapTakerWg.Add(1)
	go func() {
		defer snapTakerWg.Done()
		for {
			select {
			case <-stop:
				return
			default:
			}
			s := tr.Snapshot()
			if s.Len() < n {
				atomic.AddInt64(&readerMismatch, 1)
				t.Errorf("concurrent snapshot Len=%d < %d", s.Len(), n)
				return
			}
			// Force a traversal of the captured root.
			if mn, ok := s.Min(); !ok || mn != 0 {
				atomic.AddInt64(&readerMismatch, 1)
				t.Errorf("concurrent snapshot Min=%v,%v", mn, ok)
				return
			}
		}
	}()

	model := make(map[int]struct{}, n)
	for i := 0; i < n; i++ {
		model[i] = struct{}{}
	}
	r := rand.New(rand.NewSource(20261211))
	nextNew := n
	for b := 0; b < batches; b++ {
		ops := make([]batchTestOp, opsPerBatch)
		for i := range ops {
			switch i % 3 {
			case 0:
				ops[i] = batchTestOp{0, nextNew}
				nextNew++
				model[ops[i].key] = struct{}{}
			case 1:
				k := r.Intn(n + b*opsPerBatch)
				ops[i] = batchTestOp{1, k}
				model[k] = struct{}{}
			default:
				k := r.Intn(n)
				ops[i] = batchTestOp{2, k}
				delete(model, k)
			}
		}
		if err := applyOpsViaCallback(tr, ops); err != nil {
			t.Fatalf("batch %d: %v", b, err)
		}
	}

	close(stop)
	wg.Wait()
	snapTakerWg.Wait()

	if atomic.LoadInt64(&readerMismatch) != 0 {
		t.Fatalf("concurrent readers observed %d mismatches", atomic.LoadInt64(&readerMismatch))
	}
	if atomic.LoadInt64(&readerPasses) == 0 {
		t.Fatal("snapshot readers never performed a full pass")
	}
	// The two original snapshots must be byte-for-byte the original tree.
	if got := intAll(snap1); !reflect.DeepEqual(got, original) {
		t.Fatal("snap1 changed after consecutive commits")
	}
	if got := intAll(snap2); !reflect.DeepEqual(got, original) {
		t.Fatal("snap2 changed after consecutive commits")
	}
	// The committed tree matches the independent model.
	assertTreeEqualsModel(t, tr, model, "after-consecutive-commits")
}

// TestBatchCloneMergeStress exercises the delete/merge COW paths (including
// the generic merge sibling copy) under repeated clone + batch + rollback
// patterns at low degrees, with differential checks.
func TestBatchCloneMergeStress(t *testing.T) {
	for _, degree := range []int{2, 3} {
		const n = 3000
		tr := NewOrderedG[int](degree)
		for _, k := range rand.New(rand.NewSource(7)).Perm(n) {
			tr.ReplaceOrInsert(k)
		}
		model := make(map[int]struct{}, n)
		for i := 0; i < n; i++ {
			model[i] = struct{}{}
		}
		r := rand.New(rand.NewSource(99))
		for round := 0; round < 40; round++ {
			snap := tr.Clone()
			wantSnap := modelKeys(model)
			// The clone must match the model at capture time.
			if got := intAll(snap); !reflect.DeepEqual(got, wantSnap) {
				t.Fatalf("degree=%d round=%d: clone mismatch before batch", degree, round)
			}
			ops := genBatchOps(n, 1500, int64(round+1))
			applyOpsModel(model, ops)
			if err := tr.BatchUpdate(func(b *BatchG[int]) error {
				for _, op := range ops {
					if op.kind == 2 {
						b.Delete(op.key)
					} else {
						b.Set(op.key)
					}
				}
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			assertTreeEqualsModel(t, tr, model, fmt.Sprintf("merge-stress d=%d r=%d", degree, round))
			// The snapshot from before the round is still the old tree.
			if got := intAll(snap); !reflect.DeepEqual(got, wantSnap) {
				t.Fatalf("degree=%d round=%d: old clone mutated by commit", degree, round)
			}
			// A failed batch on top of the committed tree must not change it.
			before := intAll(tr)
			err := tr.BatchUpdate(func(b *BatchG[int]) error {
				for i := 0; i < 500; i++ {
					b.Delete(r.Intn(n + round*1500))
				}
				return errors.New("abort")
			})
			if err == nil {
				t.Fatal("expected abort error")
			}
			if got := intAll(tr); !reflect.DeepEqual(got, before) {
				t.Fatalf("degree=%d round=%d: failed batch changed tree", degree, round)
			}
		}
	}
}

// TestBatchPreservesTraversalSemantics verifies range and forward/reverse
// iteration behavior on a tree that has been through batch commits.
func TestBatchPreservesTraversalSemantics(t *testing.T) {
	tr := NewOrderedG[int](2)
	for i := 0; i < 100; i++ {
		tr.ReplaceOrInsert(i)
	}
	ops := genBatchOps(100, 300, 5)
	if err := applyOpsViaCallback(tr, ops); err != nil {
		t.Fatal(err)
	}
	model := map[int]struct{}{}
	for i := 0; i < 100; i++ {
		model[i] = struct{}{}
	}
	applyOpsModel(model, ops)
	want := modelKeys(model)

	checkRange := func(name string, got, wantRange []int) {
		t.Helper()
		if !reflect.DeepEqual(got, wantRange) {
			t.Fatalf("%s mismatch:\n got %v\nwant %v", name, got, wantRange)
		}
	}

	var got []int
	tr.AscendRange(want[len(want)/4], want[3*len(want)/4], func(v int) bool {
		got = append(got, v)
		return true
	})
	lo, hi := want[len(want)/4], want[3*len(want)/4]
	var wantRange []int
	for _, v := range want {
		if v >= lo && v < hi {
			wantRange = append(wantRange, v)
		}
	}
	checkRange("AscendRange", got, wantRange)

	got = got[:0]
	tr.AscendLessThan(want[len(want)/2], func(v int) bool {
		got = append(got, v)
		return true
	})
	checkRange("AscendLessThan", got, want[:len(want)/2])

	got = got[:0]
	tr.AscendGreaterOrEqual(want[len(want)/2], func(v int) bool {
		got = append(got, v)
		return true
	})
	checkRange("AscendGreaterOrEqual", got, want[len(want)/2:])

	got = got[:0]
	tr.DescendRange(want[3*len(want)/4], want[len(want)/4], func(v int) bool {
		got = append(got, v)
		return true
	})
	var wantDesc []int
	for i := len(want) - 1; i >= 0; i-- {
		if want[i] <= want[3*len(want)/4] && want[i] > want[len(want)/4] {
			wantDesc = append(wantDesc, want[i])
		}
	}
	checkRange("DescendRange", got, wantDesc)

	got = got[:0]
	tr.DescendLessOrEqual(want[len(want)/2], func(v int) bool {
		got = append(got, v)
		return true
	})
	wantDescLE := append([]int(nil), want[0:len(want)/2+1]...)
	for i, j := 0, len(wantDescLE)-1; i < j; i, j = i+1, j-1 {
		wantDescLE[i], wantDescLE[j] = wantDescLE[j], wantDescLE[i]
	}
	checkRange("DescendLessOrEqual", got, wantDescLE)

	got = got[:0]
	tr.DescendGreaterThan(want[len(want)/2], func(v int) bool {
		got = append(got, v)
		return true
	})
	var wantDescGT []int
	for i := len(want) - 1; i >= 0; i-- {
		if want[i] > want[len(want)/2] {
			wantDescGT = append(wantDescGT, want[i])
		}
	}
	checkRange("DescendGreaterThan", got, wantDescGT)

	// Iterator early-stop semantics are unchanged.
	seen := 0
	tr.Ascend(func(v int) bool {
		seen++
		return seen < 7
	})
	if seen != 7 {
		t.Fatalf("early stop seen=%d want 7", seen)
	}

	// Single-key DeleteMin/DeleteMax still work after batch activity.
	minBefore, _ := tr.Min()
	maxBefore, _ := tr.Max()
	if mn, ok := tr.DeleteMin(); !ok || mn != minBefore {
		t.Fatalf("DeleteMin=%v,%v want %v", mn, ok, minBefore)
	}
	if mx, ok := tr.DeleteMax(); !ok || mx != maxBefore {
		t.Fatalf("DeleteMax=%v,%v want %v", mx, ok, maxBefore)
	}
	if tr.Len() != len(want)-2 {
		t.Fatalf("Len after min/max delete=%d want %d", tr.Len(), len(want)-2)
	}
}

func BenchmarkBatchMixedG(b *testing.B) {
	const n = 100_000
	const m = 10_000
	insertP := rand.Perm(n)
	base := NewOrderedG[int](*btreeDegree)
	for _, k := range insertP {
		base.ReplaceOrInsert(k)
	}
	ops := genBatchOps(n, m, 42)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		w := base.Clone()
		err := w.BatchUpdate(func(b *BatchG[int]) error {
			for _, op := range ops {
				if op.kind == 2 {
					b.Delete(op.key)
				} else {
					b.Set(op.key)
				}
			}
			return nil
		})
		if err != nil {
			b.Fatal(err)
		}
	}
}

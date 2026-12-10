# BTree implementation for Go

This package provides an in-memory B-Tree implementation for Go, useful as
an ordered, mutable data structure.

The API is based off of the wonderful
http://godoc.org/github.com/petar/GoLLRB/llrb, and is meant to allow btree to
act as a drop-in replacement for gollrb trees.

See http://godoc.org/github.com/google/btree for documentation.

## Transactional batch updates

`BTreeG` (and the Item-based `BTree`) support atomic transactional batches:
a batch's insert/replace/delete operations are applied to a private
copy-on-write working tree and published in a single commit, so a callback
error, panic, or canceled context leaves the tree unchanged, and `Clone` /
`Snapshot` readers keep observing the old tree after later commits.

```go
err := tree.BatchUpdate(func(b *btree.BatchG[int]) error {
    b.Set(1)
    b.Delete(2)
    return nil // return an error to roll the whole batch back
})
```

See [BATCH_TX.md](BATCH_TX.md) for the full API, concurrency model, and the
four-gate acceptance harness (`go run ./cmd/btreebatchgate`).

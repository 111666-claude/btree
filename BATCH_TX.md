# 事务化批量变更（Transactional Batch）

本仓库在原有单键 `ReplaceOrInsert` / `Delete` 与有序遍历语义不变的前提下，
新增了**原子的事务化批量变更**能力：一批增、删、改要么整体提交、要么整体
回滚；回调出错、回调 panic、上下文取消时，树都保持在批次开始前的状态；
提交之后，此前通过 `Clone` / `Snapshot` 取得的旧快照与仍在遍历旧根的
读取者继续看到原树。

实现位于 [`batch_tx.go`](batch_tx.go)，验收测试位于
[`batch_tx_test.go`](batch_tx_test.go)，独立的四项门禁程序位于
[`cmd/btreebatchgate/main.go`](cmd/btreebatchgate/main.go)。

## 为什么是原子的

批量操作不直接修改当前树。每个事务开始时：

1. 在发布锁（`BTreeG.mu` 的 `RLock`）下捕获当前 `root/length/cow`；
2. 构造一棵**私有工作树**，与当前树共享尚未修改的节点，但使用一个全新的
   copy-on-write 上下文；
3. 所有 `Set/Delete` 都作用在私有工作树上。任何要修改的节点都会先按既有
   COW 逻辑复制，因此当前树以及所有旧快照引用的节点从不被原地修改；
4. `Commit` 是唯一的发布点：在 `mu.Lock` 下把工作树的
   `root/length/cow` 一次性换入当前树。

失败路径（回调返回 error、panic、`context` 取消、显式 `Rollback`）只丢弃
私有工作树，当前树的字段与节点都没有被触碰。连续提交时，每个事务都从上一
个已发布版本再做一次懒快照式的 COW 派生，因此旧版本根链始终完整。

`Clone`/`Snapshot` 的捕获与事务发布由同一把 `RWMutex` 串行化；读遍历本身
仍然无锁，延续本库 COW 的并发模型：**同一棵树同一时刻只允许一个写者，
快照（Clone/Snapshot）与原树在快照完成后可并发使用**。

## API 一览（泛型 `BTreeG[T]`）

### 1. 回调式事务（推荐）

```go
err := tree.BatchUpdate(func(b *btree.BatchG[int64]) error {
    b.Set(1)            // 插入或替换（等价于工作树上的 ReplaceOrInsert）
    b.Set(2)
    if _, ok := b.Delete(3); !ok {
        return errors.New("key 3 missing") // 整体回滚
    }
    return nil                            // nil -> 原子提交
})
```

- 回调返回 error：回滚并把该 error 原样返回。
- 回调 panic：先回滚，再**重新抛出原 panic**（`recover` 的调用方仍能观察
  到异常，且树已恢复）。
- 另有别名 `Update` / `Transaction`，语义相同。

### 2. 上下文取消

```go
ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
defer cancel()

err := tree.BatchUpdateContext(ctx, func(b *btree.BatchG[int64]) error {
    for _, op := range ops {
        if op.Delete { b.Delete(op.Key) } else { b.Set(op.Key) }
    }
    return nil
})
// ctx 已取消时返回 context.Canceled / DeadlineExceeded，不发布任何变更。
```

取消检查发生在：事务开始前、回调返回后、每次 `Set/Delete` 入口以及
`Commit`。也可以用 `tree.BatchContext(ctx)` 拿到带上下文的句柄手动控制。

### 3. 显式批量句柄

```go
b := tree.Batch()            // 或 tree.NewBatch() / tree.Begin()
b.Set(10)
b.Set(11)
b.Delete(1)
if v, ok := b.Get(10); ok { // 批内读己之写（read-your-writes）
    _ = v
}
if err := b.Commit(); err != nil { // 提交；重复提交返回 btree.ErrBatchClosed
    b.Rollback()               // 也可在任意时刻显式回滚（幂等）
}
```

句柄还提供 `Has/Min/Max/Len/Err/Closed/Mutations/Abort/Context`。

### 4. 操作切片与便捷方法

```go
ops := []btree.BatchOpG[int64]{
    btree.NewSetBatchOp[int64](1),
    btree.NewDeleteBatchOp[int64](2),
}
if err := tree.ApplyBatch(ops); err != nil { ... }       // 单一切片事务
if err := tree.ApplyBatchContext(ctx, ops); err != nil { ... }

_ = tree.BatchSet(1, 2, 3)          // 原子批量插入/替换
_ = tree.BatchDelete(1, 2, 3)        // 原子批量删除（缺失键忽略）
```

切片内同一键的多次操作按顺序执行、最后一次生效，与逐项调用的语义完全一致。

### 5. 快照

```go
snap := tree.Snapshot()   // 等价于 tree.Clone()：O(1) 懒 COW 快照
// 此后 tree 上的任意次批量提交都不会改变 snap 观察到的键集与顺序。
```

非泛型的 `btree.BTree`（`Item` 接口）提供同名包装：
`Batch / BatchContext / BatchUpdate / BatchUpdateContext / Update /
Transaction / ApplyBatch / BatchSet / BatchDelete / Begin / Snapshot`，
批量类型为别名 `btree.Batch`（即 `btree.BatchG[btree.Item]`），操作类型为
`btree.BatchOp`。

## 兼容性

- 原有 `ReplaceOrInsert`、`Delete/DeleteMin/DeleteMax`、`Get/Has/Min/Max/
  Len/Clear` 以及 `Ascend/AscendRange/AscendLessThan/AscendGreaterOrEqual`
  和四个 `Descend*` 遍历的语义、回调提前停止行为均未改变；既有测试原样
  通过。
- 顺带把上游在 `btree.go`（Go < 1.18  legacy 实现）中的 COW 合并修复
  （提交 `aeba20f`：合并右兄弟前对 `children[i+1]` 再做一次
  `mutableFor(n.cow)`）对等移植到了现代 Go 实际编译的
  `btree_generic.go`，覆盖“克隆树 + 删除合并”这一状态生命周期场景。
- `go.mod` 仍声明 `go 1.18`；新代码未使用泛型类型别名等 1.23 才支持的
  语言特性。

## 四项验收门禁与复现

```bash
# 全部单元/差分/并发测试（含 -race 建议另跑一次）
go test -count=1 ./...
go test -race -count=1 ./...

# 独立四项门禁：功能差分、5M/500k 性能与内存、状态生命周期、兼容性
go run ./cmd/btreebatchgate
# 或： bash scripts/run-gate.sh
# 随机填充基树： -fill=rand；快速冒烟： -n=200000 -m=50000 -runs=1
```

门禁程序对每一项检查打印 `[PASS]/[FAIL]`，全部通过时输出
`GATE_RESULT PASS` 并以 0 退出；任一阈值或正确性检查失败则非零退出。

在交付环境（WSL2 Ubuntu 26.04，Linux 6.18，Go 1.26.8，16 核，
`NewOrderedG[int64](32)`，顺序填充 500 万键，50 万条 1/3 增新键、
1/3 改既有键、1/3 删既有键并打乱）上的实测结果：

| 场景 | 3 次中位数耗时 | 额外峰值堆内存 | 门禁阈值 |
|---|---:|---:|---:|
| 顺序填充（默认） | **约 0.29 s**（三次 0.29/0.27/0.29） | **约 60.6 MiB** | ≤ 1.5 s / ≤ 128 MiB |
| 随机排列填充 | **约 0.28 s**（0.29/0.27/0.28） | **约 63.7 MiB** | 同上 |
| 12 个 CPU 忙等进程争抢下 | 约 0.30 s | 约 60.6 MiB | 同上 |

内存口径：每次计时运行前两次 `runtime.GC()`，以 `ReadMemStats().HeapAlloc`
为基线，用 100 µs 采样器记录批处理期间的最大堆占用，差值即“额外峰值堆
内存”；程序同时打印 `/proc/self/status` 的 `VmHWM`（进程峰值 RSS）。
上述数字随机器负载波动，但相对阈值均有 2 倍以上余量。

门禁 1 用独立 `map[int64]struct{}` 参考树逐操作建模，提交后比较升序全量
序列、降序全量序列与 `Len`，并在 degree=2/32 下覆盖错误回滚；门禁 3 在
30 万键上运行 20 轮、每轮 3000 操作的连续提交，同时有两个快照各跑一个
全量校验读取协程（严格有序 + 计数 + 求和）和一个并发 `Snapshot()` 协程，
结束后断言两个旧快照与原始序列逐键相等、活动树与参考模型一致；这些场景
在 `go test -race` 下同样通过。

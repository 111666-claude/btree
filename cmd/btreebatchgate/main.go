// Command btreebatchgate is the acceptance harness for transactional batch
// changes in github.com/google/btree.
//
// It exercises the four required gates and exits non-zero if any fails:
//
//  1. Functional correctness: committed key set/order and rollback state
//     match an independent map-backed reference tree.
//  2. Runtime quality: on 5,000,000 keys, 500,000 mixed insert/update/
//     delete operations are processed by one transactional batch; the median
//     of 3 runs must be <= 1.5s and the extra peak heap must be <= 128 MiB.
//  3. State lifecycle: callback error, panic, cancellation, two concurrent
//     snapshots with readers, and consecutive commits never disturb old
//     readers.
//  4. Compatibility: single-key replace/delete and every ordered range
//     traversal keep their documented semantics.
//
// Run from the repository root:
//
//	go run ./cmd/btreebatchgate
//
// Flags allow scaling the workload down for quick smoke runs
// (-n, -m, -runs) and choosing the base fill (-fill=seq|rand).
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/google/btree"
)

const (
	gateN        = 5_000_000
	gateM        = 500_000
	maxMedian    = 1500 * time.Millisecond
	maxExtraHeap = 128 << 20 // 128 MiB
)

// gateOp is one mixed mutation.  Kind: 0=insert new key, 1=update existing
// key, 2=delete key.  Key is the absolute int64 key/item.
type gateOp struct {
	kind byte
	key  int64
}

type recorder struct {
	failures []string
	passes   int
}

func (r *recorder) check(name string, ok bool, detail string) {
	sep := ""
	if detail != "" {
		sep = "  "
	}
	if ok {
		r.passes++
		fmt.Printf("  [PASS] %s%s%s\n", name, sep, detail)
		return
	}
	r.failures = append(r.failures, name+": "+detail)
	fmt.Printf("  [FAIL] %s%s%s\n", name, sep, detail)
}

func main() {
	n := flag.Int("n", gateN, "base key count for the performance gate")
	m := flag.Int("m", gateM, "operation count per batch for the performance gate")
	runs := flag.Int("runs", 3, "timed runs for the performance median")
	degree := flag.Int("degree", 32, "btree degree")
	fill := flag.String("fill", "seq", "base tree fill: seq (0..n-1) or rand (permuted)")
	flag.Parse()

	fmt.Printf("btree transactional batch gate\n")
	fmt.Printf("go=%s os=%s arch=%s cpus=%d degree=%d fill=%s n=%d m=%d runs=%d\n",
		runtime.Version(), runtime.GOOS, runtime.GOARCH, runtime.NumCPU(), *degree, *fill, *n, *m, *runs)
	fmt.Printf("thresholds: median <= %s, extra peak heap <= %d MiB\n\n", maxMedian, maxExtraHeap>>20)

	rec := &recorder{}

	checkFunctional(rec, *degree)
	checkLifecycle(rec, *degree)
	checkCompatibility(rec, *degree)
	perfOK := checkPerformance(rec, *n, *m, *runs, *degree, *fill)

	fmt.Println()
	if len(rec.failures) == 0 && perfOK {
		fmt.Printf("GATE_RESULT PASS (%d checks passed; all four gates satisfied)\n", rec.passes)
		os.Exit(0)
	}
	fmt.Printf("GATE_RESULT FAIL (%d passed, %d failed)\n", rec.passes, len(rec.failures))
	for _, f := range rec.failures {
		fmt.Printf("  - %s\n", f)
	}
	os.Exit(1)
}

// ---------------------------------------------------------------------------
// Gate 1: functional correctness against an independent reference.
// ---------------------------------------------------------------------------

func genGateOps(n, m int, seed int64) []gateOp {
	r := rand.New(rand.NewSource(seed))
	ops := make([]gateOp, m)
	nIns, nUpd := m/3, m/3
	i := 0
	for ; i < nIns; i++ {
		ops[i] = gateOp{0, int64(n + i)}
	}
	for ; i < nIns+nUpd; i++ {
		ops[i] = gateOp{1, r.Int63n(int64(n))}
	}
	for ; i < m; i++ {
		ops[i] = gateOp{2, r.Int63n(int64(n))}
	}
	r.Shuffle(m, func(a, b int) { ops[a], ops[b] = ops[b], ops[a] })
	return ops
}

func buildBase(n, degree int, randomFill bool) *btree.BTreeG[int64] {
	tr := btree.NewOrderedG[int64](degree)
	if randomFill {
		for _, k := range rand.Perm(n) {
			tr.ReplaceOrInsert(int64(k))
		}
	} else {
		for k := 0; k < n; k++ {
			tr.ReplaceOrInsert(int64(k))
		}
	}
	return tr
}

func applyModel(model map[int64]struct{}, ops []gateOp) {
	for _, op := range ops {
		switch op.kind {
		case 0, 1:
			model[op.key] = struct{}{}
		case 2:
			delete(model, op.key)
		}
	}
}

func modelSorted(model map[int64]struct{}) []int64 {
	out := make([]int64, 0, len(model))
	for k := range model {
		out = append(out, k)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

func applyGateOps(tr *btree.BTreeG[int64], ops []gateOp) error {
	return tr.BatchUpdate(func(b *btree.BatchG[int64]) error {
		for _, op := range ops {
			if op.kind == 2 {
				b.Delete(op.key)
			} else {
				b.Set(op.key)
			}
		}
		return nil
	})
}

func collectAsc(t *btree.BTreeG[int64]) []int64 {
	var out []int64
	t.Ascend(func(v int64) bool { out = append(out, v); return true })
	return out
}

func collectDesc(t *btree.BTreeG[int64]) []int64 {
	var out []int64
	t.Descend(func(v int64) bool { out = append(out, v); return true })
	return out
}

func checkFunctional(rec *recorder, degree int) {
	fmt.Println("[gate 1] functional correctness vs independent map")
	const n, m = 200_000, 120_000
	for _, d := range []int{2, degree} {
		tr := buildBase(n, d, false)
		model := make(map[int64]struct{}, n)
		for k := int64(0); k < n; k++ {
			model[k] = struct{}{}
		}
		ops := genGateOps(n, m, 101)
		applyModel(model, ops)

		if err := applyGateOps(tr, ops); err != nil {
			rec.check(fmt.Sprintf("commit degree=%d", d), false, err.Error())
			continue
		}
		want := modelSorted(model)
		got := collectAsc(tr)
		ok := equalInt64(got, want) && tr.Len() == len(want)
		rec.check(fmt.Sprintf("committed key set/order degree=%d", d), ok,
			fmt.Sprintf("gotLen=%d wantLen=%d", len(got), len(want)))
		rev := collectDesc(tr)
		wantRev := append([]int64(nil), want...)
		for i, j := 0, len(wantRev)-1; i < j; i, j = i+1, j-1 {
			wantRev[i], wantRev[j] = wantRev[j], wantRev[i]
		}
		rec.check(fmt.Sprintf("reverse order degree=%d", d), equalInt64(rev, wantRev),
			fmt.Sprintf("gotLen=%d wantLen=%d", len(rev), len(wantRev)))

		// Rollback state must equal the untouched base expectation.
		baseWant := make([]int64, n)
		for k := range baseWant {
			baseWant[k] = int64(k)
		}
		rb := buildBase(n, d, false)
		rbErr := rb.BatchUpdate(func(b *btree.BatchG[int64]) error {
			for i := 0; i < 5000; i++ {
				b.Set(int64(n + i))
			}
			b.Delete(0)
			return errors.New("rollback me")
		})
		rbGot := collectAsc(rb)
		rec.check(fmt.Sprintf("error callback rollback degree=%d", d),
			rbErr != nil && equalInt64(rbGot, baseWant),
			fmt.Sprintf("err=%v len=%d", rbErr, len(rbGot)))
	}
	fmt.Println()
}

func equalInt64(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// ---------------------------------------------------------------------------
// Gate 3: state lifecycle under failure, cancellation and concurrency.
// ---------------------------------------------------------------------------

func checkLifecycle(rec *recorder, degree int) {
	fmt.Println("[gate 3] lifecycle: error / panic / cancel / snapshots / commits")

	// --- callback error ---------------------------------------------------
	tr := buildBase(20_000, degree, false)
	wantBase := make([]int64, 20_000)
	for i := range wantBase {
		wantBase[i] = int64(i)
	}
	err := tr.BatchUpdate(func(b *btree.BatchG[int64]) error {
		b.Set(9_000_001)
		b.Delete(0)
		return errors.New("boom")
	})
	rec.check("callback error rolls back", err != nil && equalInt64(collectAsc(tr), wantBase),
		fmt.Sprintf("err=%v len=%d", err, tr.Len()))

	// --- callback panic ---------------------------------------------------
	panicked := false
	func() {
		defer func() {
			if r := recover(); r != nil {
				panicked = fmt.Sprint(r) == "panic-boom"
			}
		}()
		_ = tr.BatchUpdate(func(b *btree.BatchG[int64]) error {
			b.Set(9_000_002)
			b.Delete(1)
			panic("panic-boom")
		})
	}()
	rec.check("callback panic rolls back and propagates",
		panicked && equalInt64(collectAsc(tr), wantBase),
		fmt.Sprintf("panicked=%v len=%d hasNew=%v", panicked, tr.Len(), tr.Has(9_000_002)))

	// --- cancellation -----------------------------------------------------
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err = tr.BatchUpdateContext(ctx, func(b *btree.BatchG[int64]) error {
		b.Set(9_000_003)
		return nil
	})
	rec.check("pre-canceled context aborts", errors.Is(err, context.Canceled) && equalInt64(collectAsc(tr), wantBase),
		fmt.Sprintf("err=%v", err))

	ctx2, cancel2 := context.WithCancel(context.Background())
	err = tr.BatchUpdateContext(ctx2, func(b *btree.BatchG[int64]) error {
		b.Set(9_000_004)
		b.Delete(2)
		cancel2()
		return nil
	})
	rec.check("mid-callback cancel rolls back", errors.Is(err, context.Canceled) && equalInt64(collectAsc(tr), wantBase),
		fmt.Sprintf("err=%v hasNew=%v", err, tr.Has(9_000_004)))

	// --- two concurrent snapshots + readers + consecutive commits ----------
	const n = 300_000
	const batches = 20
	const opsPerBatch = 3000
	big := buildBase(n, degree, false)
	original := make([]int64, n)
	var sumOriginal int64
	for i := 0; i < n; i++ {
		original[i] = int64(i)
		sumOriginal += int64(i)
	}
	snap1 := big.Snapshot()
	snap2 := big.Clone()

	var mismatches int64
	var passes int64
	var wg sync.WaitGroup
	stop := make(chan struct{})
	readers := 2
	wg.Add(readers)
	for _, s := range []*btree.BTreeG[int64]{snap1, snap2} {
		go func(s *btree.BTreeG[int64]) {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				var count int64
				var sum int64
				prev := int64(-1)
				ordered := true
				s.Ascend(func(v int64) bool {
					if v <= prev {
						ordered = false
					}
					prev = v
					count++
					sum += v
					return true
				})
				atomic.AddInt64(&passes, 1)
				if !ordered || count != n || sum != sumOriginal {
					atomic.AddInt64(&mismatches, 1)
					return
				}
			}
		}(s)
	}

	// Concurrent snapshot captures during publication.
	var snapWg sync.WaitGroup
	snapWg.Add(1)
	go func() {
		defer snapWg.Done()
		for {
			select {
			case <-stop:
				return
			default:
			}
			s := big.Snapshot()
			if s.Len() < n {
				atomic.AddInt64(&mismatches, 1)
				return
			}
			if mn, ok := s.Min(); !ok || mn != 0 {
				atomic.AddInt64(&mismatches, 1)
				return
			}
		}
	}()

	model := make(map[int64]struct{}, n)
	for k := int64(0); k < n; k++ {
		model[k] = struct{}{}
	}
	r := rand.New(rand.NewSource(777))
	nextNew := int64(n)
	for b := 0; b < batches; b++ {
		ops := make([]gateOp, opsPerBatch)
		for i := range ops {
			switch i % 3 {
			case 0:
				ops[i] = gateOp{0, nextNew}
				nextNew++
				model[ops[i].key] = struct{}{}
			case 1:
				k := r.Int63n(int64(n + b*opsPerBatch))
				ops[i] = gateOp{1, k}
				model[k] = struct{}{}
			default:
				k := r.Int63n(n)
				ops[i] = gateOp{2, k}
				delete(model, k)
			}
		}
		if err := applyGateOps(big, ops); err != nil {
			rec.check("consecutive commits", false, err.Error())
			break
		}
	}
	close(stop)
	wg.Wait()
	snapWg.Wait()

	rec.check("concurrent snapshot readers always see original",
		atomic.LoadInt64(&mismatches) == 0 && atomic.LoadInt64(&passes) > 0,
		fmt.Sprintf("mismatches=%d fullPasses=%d", atomic.LoadInt64(&mismatches), atomic.LoadInt64(&passes)))
	rec.check("snapshot 1 unchanged after consecutive commits",
		equalInt64(collectAsc(snap1), original), "deep equal original")
	rec.check("snapshot 2 unchanged after consecutive commits",
		equalInt64(collectAsc(snap2), original), "deep equal original")
	want := modelSorted(model)
	rec.check("live tree matches reference after consecutive commits",
		equalInt64(collectAsc(big), want) && big.Len() == len(want),
		fmt.Sprintf("liveLen=%d wantLen=%d", big.Len(), len(want)))
	fmt.Println()
}

// ---------------------------------------------------------------------------
// Gate 4: compatibility with existing single-key and traversal semantics.
// ---------------------------------------------------------------------------

func checkCompatibility(rec *recorder, degree int) {
	fmt.Println("[gate 4] compatibility with existing API semantics")
	tr := btree.NewOrderedG[int64](degree)
	for i := int64(0); i < 100; i++ {
		tr.ReplaceOrInsert(i)
	}
	// Single-key replace returns the previous item.
	old, replaced := tr.ReplaceOrInsert(int64(50))
	rec.check("ReplaceOrInsert replacement returns old", replaced && old == 50,
		fmt.Sprintf("old=%d replaced=%v", old, replaced))
	// Insert new returns zero,false.
	old, replaced = tr.ReplaceOrInsert(int64(100))
	rec.check("ReplaceOrInsert new returns false", !replaced && old == 0,
		fmt.Sprintf("old=%d replaced=%v", old, replaced))
	// Delete returns removed item; missing delete returns false.
	removed, ok := tr.Delete(int64(10))
	rec.check("Delete existing returns item", ok && removed == 10, fmt.Sprintf("removed=%d ok=%v", removed, ok))
	_, ok = tr.Delete(int64(9999))
	rec.check("Delete missing returns false", !ok, fmt.Sprintf("ok=%v", ok))
	// DeleteMin/Max.
	mn, _ := tr.Min()
	dmin, ok := tr.DeleteMin()
	rec.check("DeleteMin", ok && dmin == mn && dmin == 0, fmt.Sprintf("min=%d deleted=%d ok=%v", mn, dmin, ok))
	mx, _ := tr.Max()
	dmax, ok := tr.DeleteMax()
	rec.check("DeleteMax", ok && dmax == mx && dmax == 100, fmt.Sprintf("max=%d deleted=%d ok=%v", mx, dmax, ok))

	// Range semantics on the remaining set (0..100 minus {0,10,100}).
	var got []int64
	tr.AscendRange(40, 60, func(v int64) bool { got = append(got, v); return true })
	wantRange := []int64{40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59}
	rec.check("AscendRange [40,60)", equalInt64(got, wantRange), fmt.Sprintf("got=%v", got))

	got = got[:0]
	tr.DescendRange(60, 40, func(v int64) bool { got = append(got, v); return true })
	wantDesc := []int64{60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41}
	rec.check("DescendRange [60,40)", equalInt64(got, wantDesc), fmt.Sprintf("got=%v", got))

	// Early stop.
	seen := 0
	tr.Ascend(func(v int64) bool { seen++; return seen < 5 })
	rec.check("iterator early stop", seen == 5, fmt.Sprintf("seen=%d", seen))

	// Batch usage must not change the semantics above on the live tree.
	err := tr.BatchSet(int64(1000), int64(1001))
	rec.check("BatchSet on live tree", err == nil && tr.Has(1000) && tr.Has(1001), errString(err))
	err = tr.BatchDelete(int64(1000))
	rec.check("BatchDelete on live tree", err == nil && !tr.Has(1000) && tr.Has(1001), errString(err))
	fmt.Println()
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// ---------------------------------------------------------------------------
// Gate 2: 5M keys / 500k mixed ops, median-of-3 time and extra peak memory.
// ---------------------------------------------------------------------------

func heapAlloc() uint64 {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	return ms.HeapAlloc
}

// samplePeakHeap tracks the maximum HeapAlloc until stop closes.  Uses the
// old atomic API so the harness stays buildable under the module's go 1.18
// language setting.
func samplePeakHeap(stop <-chan struct{}, peak *uint64) {
	ticker := time.NewTicker(100 * time.Microsecond)
	defer ticker.Stop()
	var ms runtime.MemStats
	for {
		select {
		case <-stop:
			runtime.ReadMemStats(&ms)
			for {
				old := atomic.LoadUint64(peak)
				if ms.HeapAlloc <= old || atomic.CompareAndSwapUint64(peak, old, ms.HeapAlloc) {
					return
				}
			}
		case <-ticker.C:
			runtime.ReadMemStats(&ms)
			for {
				old := atomic.LoadUint64(peak)
				if ms.HeapAlloc <= old || atomic.CompareAndSwapUint64(peak, old, ms.HeapAlloc) {
					break
				}
			}
		}
	}
}

func procHighWaterRSSMiB() float64 {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return -1
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "VmHWM:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				kb, err := strconv.ParseUint(fields[1], 10, 64)
				if err == nil {
					return float64(kb) / 1024
				}
			}
		}
	}
	return -1
}

func checkPerformance(rec *recorder, n, m, runs, degree int, fill string) bool {
	fmt.Printf("[gate 2] performance: n=%d m=%d runs=%d degree=%d fill=%s\n", n, m, runs, degree, fill)
	randomFill := fill == "rand"

	t0 := time.Now()
	base := buildBase(n, degree, randomFill)
	runtime.GC()
	runtime.GC()
	fmt.Printf("  base tree built in %v (Len=%d, live HeapAlloc=%.1f MiB, VmHWM=%.1f MiB)\n",
		time.Since(t0), base.Len(), float64(heapAlloc())/(1<<20), procHighWaterRSSMiB())

	ops := genGateOps(n, m, 4242)
	fmt.Printf("  generated %d ops\n", len(ops))

	times := make([]time.Duration, 0, runs)
	extraPeaks := make([]uint64, 0, runs)
	for r := 0; r < runs; r++ {
		runtime.GC()
		runtime.GC()
		before := heapAlloc()

		var peak uint64
		stop := make(chan struct{})
		go samplePeakHeap(stop, &peak)

		start := time.Now()
		// Each run works on a fresh lazy snapshot of the pristine base and
		// drives the shipped transactional handle API.  Snapshot/Clone is
		// O(1) and is excluded from the batch timing; the timed region covers
		// batch begin, all mutations and atomic commit.
		w := base.Snapshot()
		b := w.Batch()
		for i := range ops {
			if ops[i].kind == 2 {
				b.Delete(ops[i].key)
			} else {
				b.Set(ops[i].key)
			}
		}
		if err := b.Commit(); err != nil {
			close(stop)
			rec.check(fmt.Sprintf("run %d commit", r), false, err.Error())
			return false
		}
		dur := time.Since(start)
		close(stop)
		time.Sleep(2 * time.Millisecond) // let the sampler record its final sample
		p := atomic.LoadUint64(&peak)

		times = append(times, dur)
		extra := uint64(0)
		if p > before {
			extra = p - before
		}
		extraPeaks = append(extraPeaks, extra)
		fmt.Printf("  run %d: time=%8v  extraPeakHeap=%6.1f MiB (peak %.1f / before %.1f MiB)  committedLen=%d  VmHWM=%.1f MiB\n",
			r, dur, float64(extra)/(1<<20), float64(p)/(1<<20), float64(before)/(1<<20), w.Len(), procHighWaterRSSMiB())

		// Keep the committed tree alive until the measurement is reported,
		// then drop it and force GC so the next run starts from the base.
		runtime.KeepAlive(w)
		w = nil
		runtime.GC()
	}

	sorted := append([]time.Duration(nil), times...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	median := sorted[len(sorted)/2]
	var maxExtra uint64
	for _, e := range extraPeaks {
		if e > maxExtra {
			maxExtra = e
		}
	}
	fmt.Printf("  median time = %v (all runs: %v)\n", median, times)
	fmt.Printf("  max extra peak heap = %.1f MiB (limit %d MiB)\n", float64(maxExtra)/(1<<20), maxExtraHeap>>20)

	timeOK := median <= maxMedian
	memOK := maxExtra <= uint64(maxExtraHeap)
	rec.check(fmt.Sprintf("median time <= %s", maxMedian), timeOK, fmt.Sprintf("median=%v", median))
	rec.check("extra peak memory <= 128 MiB", memOK, fmt.Sprintf("maxExtra=%.1f MiB", float64(maxExtra)/(1<<20)))
	return timeOK && memOK
}

package kdtree_test

import (
	"errors"
	"math"
	"math/rand"
	"slices"
	"sort"
	"sync"
	"testing"

	"github.com/hongshibao/go-kdtree"
)

func squaredDistance(a, b []float64) float64 {
	var ret float64
	for i := range a {
		tmp := a[i] - b[i]
		ret += tmp * tmp
	}
	return ret
}

// EuclideanPoint is a pointer-type point using the squared Euclidean distance.
type EuclideanPoint struct {
	kdtree.PointBase
}

var _ kdtree.Point[*EuclideanPoint] = (*EuclideanPoint)(nil)

func (p *EuclideanPoint) Distance(other *EuclideanPoint) float64 {
	return squaredDistance(p.Vec, other.Vec)
}

func (p *EuclideanPoint) PlaneDistance(val float64, dim int) float64 {
	tmp := p.GetValue(dim) - val
	return tmp * tmp
}

func NewEuclideanPoint(vals ...float64) *EuclideanPoint {
	ret := &EuclideanPoint{
		PointBase: kdtree.NewPointBase(vals),
	}
	return ret
}

// ValuePoint is like EuclideanPoint but a value type, so trees of non-pointer
// points are tested too.
type ValuePoint struct {
	kdtree.PointBase
}

var _ kdtree.Point[ValuePoint] = ValuePoint{}

func (p ValuePoint) Distance(other ValuePoint) float64 {
	return squaredDistance(p.Vec, other.Vec)
}

func (p ValuePoint) PlaneDistance(val float64, dim int) float64 {
	tmp := p.GetValue(dim) - val
	return tmp * tmp
}

func NewValuePoint(vals ...float64) ValuePoint {
	return ValuePoint{PointBase: kdtree.NewPointBase(vals)}
}

type coordinates interface {
	Dim() int
	GetValue(dim int) float64
}

func equal(p1, p2 coordinates) bool {
	for i := 0; i < p1.Dim(); i++ {
		if p1.GetValue(i) != p2.GetValue(i) {
			return false
		}
	}
	return true
}

func checkKNNResult(t *testing.T, ans []*EuclideanPoint, points ...*EuclideanPoint) {
	t.Helper()
	if len(ans) != len(points) {
		t.Fatal("KNN result length error")
	}
	for i := 0; i < len(ans); i++ {
		if !equal(ans[i], points[i]) {
			t.Error("KNN results are wrong")
		}
	}
}

// mustNew builds a tree and fails the test or benchmark if New returns an
// error.
func mustNew[P kdtree.Point[P]](tb testing.TB, points []P) *kdtree.KDTree[P] {
	tb.Helper()
	tree, err := kdtree.New(points)
	if err != nil {
		tb.Fatal(err)
	}
	return tree
}

func TestKNN(t *testing.T) {
	// case 1
	{
		p1 := NewEuclideanPoint(0.0, 0.0, 0.0)
		p2 := NewEuclideanPoint(0.0, 0.0, 1.0)
		p3 := NewEuclideanPoint(0.0, 1.0, 0.0)
		p4 := NewEuclideanPoint(1.0, 0.0, 0.0)
		points := make([]*EuclideanPoint, 0)
		points = append(points, p1)
		points = append(points, p2)
		points = append(points, p3)
		points = append(points, p4)
		tree := mustNew(t, points)
		ans := tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.1), 2)
		checkKNNResult(t, ans, p1, p2)
	}
	// case 2
	{
		p1 := NewEuclideanPoint(0.0, 0.0, 0.0)
		p2 := NewEuclideanPoint(0.0, 0.0, 1.0)
		p3 := NewEuclideanPoint(0.0, 1.0, 0.0)
		p4 := NewEuclideanPoint(1.0, 0.0, 0.0)
		p5 := NewEuclideanPoint(0.0, 0.0, 0.0)
		p6 := NewEuclideanPoint(0.0, 0.0, 0.1)
		p7 := NewEuclideanPoint(1.0, 1.0, 1.0)
		points := make([]*EuclideanPoint, 0)
		points = append(points, p1)
		points = append(points, p2)
		points = append(points, p3)
		points = append(points, p4)
		points = append(points, p5)
		points = append(points, p6)
		points = append(points, p7)
		tree := mustNew(t, points)
		ans := tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.0), 3)
		checkKNNResult(t, ans, p1, p5, p6)
		ans = tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.0), 4)
		if !equal(ans[3], p2) && !equal(ans[3], p3) && !equal(ans[3], p4) {
			t.Error("KNN results are wrong")
		}
		ans = tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.0), 7)
		if !equal(ans[6], p7) {
			t.Error("KNN results are wrong")
		}
	}
	// case 3
	{
		points := []*EuclideanPoint{
			NewEuclideanPoint(0.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 1.0),
			NewEuclideanPoint(0.0, 1.0, 0.0),
			NewEuclideanPoint(1.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 0.1),
			NewEuclideanPoint(1.0, 1.0, 1.0),
			NewEuclideanPoint(0.1, 0.1, 0.1),
		}
		tree := mustNew(t, points)
		ans := tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.0), 7)
		if len(ans) != 7 {
			t.Errorf("expected 7 points, actual: %v", len(ans))
		}
	}
	// case 4
	{
		points := []*EuclideanPoint{
			NewEuclideanPoint(0.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 0.0),
		}
		tree := mustNew(t, points)
		ans := tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.0), 3)
		if len(ans) != 3 {
			t.Errorf("expected 3 points, actual: %v", len(ans))
		}
	}
}

func randomPoints[P any](r *rand.Rand, n, dim int, grid bool, newPoint func(...float64) P) []P {
	points := make([]P, n)
	for i := range points {
		vals := make([]float64, dim)
		for j := range vals {
			if grid {
				// Few distinct values, so many points tie on every axis.
				vals[j] = float64(r.Intn(4))
			} else {
				vals[j] = r.Float64()
			}
		}
		points[i] = newPoint(vals...)
	}
	return points
}

func bruteForceDistances[P kdtree.Point[P]](points []P, target P, k int) []float64 {
	dists := make([]float64, len(points))
	for i, p := range points {
		dists[i] = target.Distance(p)
	}
	sort.Float64s(dists)
	if k > len(dists) {
		k = len(dists)
	}
	return dists[:k]
}

func checkMatchesBruteForce[P kdtree.Point[P]](t *testing.T, newPoint func(...float64) P) {
	r := rand.New(rand.NewSource(1))
	for iter := 0; iter < 300; iter++ {
		dim := 1 + r.Intn(4)
		n := 1 + r.Intn(200)
		grid := iter%2 == 0
		points := randomPoints(r, n, dim, grid, newPoint)
		tree := mustNew(t, points)
		for q := 0; q < 20; q++ {
			target := randomPoints(r, 1, dim, grid, newPoint)[0]
			k := 1 + r.Intn(n+3)
			got := tree.KNN(target, k)
			want := bruteForceDistances(points, target, k)
			if len(got) != len(want) {
				t.Fatalf("dim=%d n=%d k=%d: got %d points, want %d", dim, n, k, len(got), len(want))
			}
			for i := range got {
				if d := target.Distance(got[i]); d != want[i] {
					t.Fatalf("dim=%d n=%d k=%d: result %d has distance %v, want %v", dim, n, k, i, d, want[i])
				}
			}
		}
	}
}

func TestKNNMatchesBruteForce(t *testing.T) {
	t.Run("pointer", func(t *testing.T) { checkMatchesBruteForce(t, NewEuclideanPoint) })
	t.Run("value", func(t *testing.T) { checkMatchesBruteForce(t, NewValuePoint) })
}

func checkWithinMatchesBruteForce[P kdtree.Point[P]](t *testing.T, newPoint func(...float64) P) {
	r := rand.New(rand.NewSource(5))
	for iter := 0; iter < 300; iter++ {
		dim := 1 + r.Intn(4)
		n := 1 + r.Intn(200)
		grid := iter%2 == 0
		points := randomPoints(r, n, dim, grid, newPoint)
		tree := mustNew(t, points)
		for q := 0; q < 20; q++ {
			target := randomPoints(r, 1, dim, grid, newPoint)[0]
			all := bruteForceDistances(points, target, n)
			// Mostly use some point's distance as the radius, so points
			// exactly on the boundary are tested; sometimes 0, or beyond
			// every point.
			var radius float64
			switch q % 4 {
			case 0:
				radius = 0
			case 1:
				radius = all[n-1] + 1
			default:
				radius = all[r.Intn(n)]
			}
			var want []float64
			for _, d := range all {
				if d <= radius {
					want = append(want, d)
				}
			}
			got := tree.Within(target, radius)
			if len(got) != len(want) {
				t.Fatalf("dim=%d n=%d r=%v: got %d points, want %d", dim, n, radius, len(got), len(want))
			}
			for i := range got {
				if d := target.Distance(got[i]); d != want[i] {
					t.Fatalf("dim=%d n=%d r=%v: result %d has distance %v, want %v", dim, n, radius, i, d, want[i])
				}
			}
		}
	}
}

func TestWithinMatchesBruteForce(t *testing.T) {
	t.Run("pointer", func(t *testing.T) { checkWithinMatchesBruteForce(t, NewEuclideanPoint) })
	t.Run("value", func(t *testing.T) { checkWithinMatchesBruteForce(t, NewValuePoint) })
}

func inside(vals, lo, hi []float64) bool {
	for i, v := range vals {
		if v < lo[i] || v > hi[i] {
			return false
		}
	}
	return true
}

func TestInBoxMatchesBruteForce(t *testing.T) {
	r := rand.New(rand.NewSource(6))
	for iter := 0; iter < 300; iter++ {
		dim := 1 + r.Intn(4)
		n := 1 + r.Intn(200)
		grid := iter%2 == 0
		points := randomPoints(r, n, dim, grid, NewEuclideanPoint)
		tree := mustNew(t, points)
		for q := 0; q < 20; q++ {
			// Corners are drawn like the points, so with grid data many
			// points lie exactly on the box's faces.
			a := randomPoints(r, 1, dim, grid, NewEuclideanPoint)[0].Vec
			b := randomPoints(r, 1, dim, grid, NewEuclideanPoint)[0].Vec
			lo, hi := make([]float64, dim), make([]float64, dim)
			for i := range lo {
				lo[i], hi[i] = min(a[i], b[i]), max(a[i], b[i])
			}
			want := make(map[*EuclideanPoint]bool)
			for _, p := range points {
				if inside(p.Vec, lo, hi) {
					want[p] = true
				}
			}
			got := tree.InBox(lo, hi)
			if len(got) != len(want) {
				t.Fatalf("dim=%d n=%d box=%v-%v: got %d points, want %d", dim, n, lo, hi, len(got), len(want))
			}
			for _, p := range got {
				if !want[p] {
					t.Fatalf("dim=%d n=%d box=%v-%v: unexpected or repeated point %v", dim, n, lo, hi, p.Vec)
				}
				delete(want, p)
			}
		}
	}
}

func TestWithinInBoxAndLenEdgeCases(t *testing.T) {
	p1, p2, p3 := NewEuclideanPoint(0.0, 0.0), NewEuclideanPoint(1.0, 1.0), NewEuclideanPoint(2.0, 0.0)
	tree := mustNew(t, []*EuclideanPoint{p3, p2, p1})
	target := NewEuclideanPoint(0.0, 0.0)
	if tree.Len() != 3 {
		t.Errorf("expected Len 3, actual: %v", tree.Len())
	}
	// Boundaries are inclusive: p2 is at squared distance exactly 2, and on
	// the box's corner.
	checkKNNResult(t, tree.Within(target, 2.0), p1, p2)
	if got := tree.InBox([]float64{0.0, 0.0}, []float64{1.0, 1.0}); len(got) != 2 {
		t.Errorf("InBox with points on its faces: expected 2 points, actual: %v", len(got))
	}
	for name, got := range map[string][]*EuclideanPoint{
		"Within with negative radius": tree.Within(target, -1.0),
		"Within with NaN radius":      tree.Within(target, math.NaN()),
		"InBox with lo > hi":          tree.InBox([]float64{1.0, 1.0}, []float64{0.0, 0.0}),
		"InBox with a NaN bound":      tree.InBox([]float64{math.NaN(), 0.0}, []float64{2.0, 2.0}),
		"InBox away from all points":  tree.InBox([]float64{5.0, 5.0}, []float64{6.0, 6.0}),
	} {
		if got != nil {
			t.Errorf("%s: expected nil, actual: %v", name, got)
		}
	}

	for name, empty := range map[string]*kdtree.KDTree[*EuclideanPoint]{"empty": mustNew[*EuclideanPoint](t, nil), "nil": nil} {
		if empty.Len() != 0 {
			t.Errorf("%s tree: expected Len 0, actual: %v", name, empty.Len())
		}
		if got := empty.Within(target, 1.0); got != nil {
			t.Errorf("%s tree: Within expected nil, actual: %v", name, got)
		}
		if got := empty.InBox([]float64{0.0, 0.0}, []float64{1.0, 1.0}); got != nil {
			t.Errorf("%s tree: InBox expected nil, actual: %v", name, got)
		}
	}
}

// AnyPoint lets one tree hold points of different types.
type AnyPoint interface {
	kdtree.Point[AnyPoint]
}

// taggedPoint implements AnyPoint with value methods, so both taggedPoint and
// *taggedPoint are AnyPoints of different dynamic types.
type taggedPoint struct {
	kdtree.PointBase
}

func (p taggedPoint) Distance(other AnyPoint) float64 {
	var ret float64
	for i := 0; i < p.Dim(); i++ {
		tmp := p.GetValue(i) - other.GetValue(i)
		ret += tmp * tmp
	}
	return ret
}

func (p taggedPoint) PlaneDistance(val float64, dim int) float64 {
	tmp := p.GetValue(dim) - val
	return tmp * tmp
}

func TestInterfacePointType(t *testing.T) {
	near := &taggedPoint{kdtree.NewPointBase([]float64{1.0, 1.0})}
	tree := mustNew(t, []AnyPoint{
		taggedPoint{kdtree.NewPointBase([]float64{0.0, 0.0})},
		near,
		taggedPoint{kdtree.NewPointBase([]float64{5.0, 5.0})},
	})
	ans := tree.KNN(taggedPoint{kdtree.NewPointBase([]float64{0.9, 0.9})}, 2)
	if len(ans) != 2 || ans[0] != AnyPoint(near) {
		t.Fatalf("expected the *taggedPoint at (1, 1) first, actual: %v", ans)
	}
	if p, ok := ans[1].(taggedPoint); !ok || !equal(p, NewValuePoint(0.0, 0.0)) {
		t.Errorf("expected the taggedPoint at (0, 0) second, actual: %v", ans[1])
	}
}

func TestKNNEdgeCases(t *testing.T) {
	target := NewEuclideanPoint(0.0, 0.0)
	tree := mustNew(t, []*EuclideanPoint{NewEuclideanPoint(0.0, 0.0), NewEuclideanPoint(1.0, 1.0)})
	for _, k := range []int{0, -1} {
		if ans := tree.KNN(target, k); ans != nil {
			t.Errorf("KNN with k=%d: expected nil, actual: %v", k, ans)
		}
	}
	if ans := tree.KNN(target, 5); len(ans) != 2 {
		t.Errorf("KNN with k > size: expected 2 points, actual: %v", len(ans))
	}

	for name, empty := range map[string]*kdtree.KDTree[*EuclideanPoint]{"empty": mustNew[*EuclideanPoint](t, nil), "nil": nil} {
		if empty.Dim() != 0 {
			t.Errorf("%s tree: expected Dim 0, actual: %v", name, empty.Dim())
		}
		if ans := empty.KNN(target, 1); ans != nil {
			t.Errorf("%s tree: expected nil, actual: %v", name, ans)
		}
	}
	if tree, err := kdtree.New([]*EuclideanPoint{}); tree == nil || err != nil {
		t.Errorf("New with no points: got %v, %v; want an empty tree and no error", tree, err)
	}
}

func TestNewDoesNotModifyInput(t *testing.T) {
	points := []*EuclideanPoint{
		NewEuclideanPoint(5.0), NewEuclideanPoint(4.0), NewEuclideanPoint(3.0),
		NewEuclideanPoint(2.0), NewEuclideanPoint(1.0),
	}
	orig := append([]*EuclideanPoint(nil), points...)
	mustNew(t, points)
	for i := range points {
		if points[i] != orig[i] {
			t.Fatalf("input slice was reordered at index %d", i)
		}
	}
}

// expectPanicWith runs f and checks that it panics with an error wrapping
// want.
func expectPanicWith(t *testing.T, name string, want error, f func()) {
	t.Helper()
	r := func() (r interface{}) {
		defer func() { r = recover() }()
		f()
		return nil
	}()
	if err, ok := r.(error); !ok || !errors.Is(err, want) {
		t.Errorf("%s: got panic value %v; want an error wrapping %v", name, r, want)
	}
}

func TestDimensionChecks(t *testing.T) {
	for _, c := range []struct {
		name   string
		points []*EuclideanPoint
		want   error
	}{
		{"zero-dimension points", []*EuclideanPoint{NewEuclideanPoint(), NewEuclideanPoint()}, kdtree.ErrZeroDimensions},
		{"mixed-dimension points", []*EuclideanPoint{NewEuclideanPoint(0.0, 0.0), NewEuclideanPoint(0.0, 0.0, 0.0)}, kdtree.ErrDimensionMismatch},
	} {
		tree, err := kdtree.New(c.points)
		if tree != nil || !errors.Is(err, c.want) {
			t.Errorf("%s: got %v, %v; want nil and an error wrapping %v", c.name, tree, err, c.want)
		}
	}

	tree := mustNew(t, []*EuclideanPoint{NewEuclideanPoint(0.0, 0.0, 0.0), NewEuclideanPoint(1.0, 1.0, 1.0)})
	expectPanicWith(t, "target with wrong dimension", kdtree.ErrDimensionMismatch, func() {
		tree.KNN(NewEuclideanPoint(0.0, 0.0), 1)
	})
	expectPanicWith(t, "Within with wrong-dimension target", kdtree.ErrDimensionMismatch, func() {
		tree.Within(NewEuclideanPoint(0.0, 0.0), 1.0)
	})
	expectPanicWith(t, "InBox with short lo", kdtree.ErrDimensionMismatch, func() {
		tree.InBox([]float64{0.0, 0.0}, []float64{1.0, 1.0, 1.0})
	})
	expectPanicWith(t, "InBox with short hi", kdtree.ErrDimensionMismatch, func() {
		tree.InBox([]float64{0.0, 0.0, 0.0}, []float64{1.0, 1.0})
	})
}

// TestConcurrentQueries runs queries from several goroutines at once. Under
// the race detector it checks the package's promise that queries do not
// modify a tree.
func TestConcurrentQueries(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	tree := mustNew(t, randomPoints(r, 2000, 3, false, NewEuclideanPoint))
	targets := randomPoints(r, 50, 3, false, NewEuclideanPoint)
	lo, hi := []float64{0.2, 0.2, 0.2}, []float64{0.6, 0.6, 0.6}
	wantKNN := make([][]*EuclideanPoint, len(targets))
	wantWithin := make([][]*EuclideanPoint, len(targets))
	for i, target := range targets {
		wantKNN[i] = tree.KNN(target, 5)
		wantWithin[i] = tree.Within(target, 0.01)
	}
	wantInBox := len(tree.InBox(lo, hi))

	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for i, target := range targets {
				if !slices.Equal(tree.KNN(target, 5), wantKNN[i]) ||
					!slices.Equal(tree.Within(target, 0.01), wantWithin[i]) ||
					len(tree.InBox(lo, hi)) != wantInBox {
					t.Errorf("concurrent queries for target %d gave different results", i)
					return
				}
			}
		})
	}
	wg.Wait()
}

func TestManyDuplicates(t *testing.T) {
	points := make([]*EuclideanPoint, 20000)
	for i := range points {
		points[i] = NewEuclideanPoint(1.0, 1.0, 1.0)
	}
	points[123] = NewEuclideanPoint(0.0, 0.0, 0.0)
	tree := mustNew(t, points)
	ans := tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.0), 2)
	checkKNNResult(t, ans, points[123], points[0])
}

func TestDeprecatedNewKDTree(t *testing.T) {
	p1 := NewEuclideanPoint(0.0, 0.0)
	p2 := NewEuclideanPoint(1.0, 1.0)
	tree := kdtree.NewKDTree([]*EuclideanPoint{p2, p1})
	checkKNNResult(t, tree.KNN(NewEuclideanPoint(0.1, 0.1), 2), p1, p2)

	// NewKDTree panics where New returns an error.
	expectPanicWith(t, "NewKDTree with mixed dimensions", kdtree.ErrDimensionMismatch, func() {
		kdtree.NewKDTree([]*EuclideanPoint{NewEuclideanPoint(0.0), NewEuclideanPoint(0.0, 0.0)})
	})
}

func BenchmarkNew(b *testing.B) {
	points := randomPoints(rand.New(rand.NewSource(3)), 100000, 3, false, NewEuclideanPoint)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		mustNew(b, points)
	}
}

func BenchmarkNewDuplicates(b *testing.B) {
	points := make([]*EuclideanPoint, 20000)
	for i := range points {
		points[i] = NewEuclideanPoint(1.0, 1.0, 1.0)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		mustNew(b, points)
	}
}

func benchmarkKNN[P kdtree.Point[P]](b *testing.B, newPoint func(...float64) P) {
	tree := mustNew(b, randomPoints(rand.New(rand.NewSource(4)), 100000, 3, false, newPoint))
	target := newPoint(0.5, 0.5, 0.5)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tree.KNN(target, 10)
	}
}

func BenchmarkKNN(b *testing.B)      { benchmarkKNN(b, NewEuclideanPoint) }
func BenchmarkKNNValue(b *testing.B) { benchmarkKNN(b, NewValuePoint) }

func BenchmarkWithin(b *testing.B) {
	tree := mustNew(b, randomPoints(rand.New(rand.NewSource(4)), 100000, 3, false, NewEuclideanPoint))
	target := NewEuclideanPoint(0.5, 0.5, 0.5)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		// A sphere of radius 0.03 holds 10 of the points. The distance is
		// squared, so the radius is too.
		tree.Within(target, 0.03*0.03)
	}
}

func BenchmarkInBox(b *testing.B) {
	tree := mustNew(b, randomPoints(rand.New(rand.NewSource(4)), 100000, 3, false, NewEuclideanPoint))
	// A cube of side 0.05 holds 8 of the points.
	lo, hi := []float64{0.475, 0.475, 0.475}, []float64{0.525, 0.525, 0.525}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tree.InBox(lo, hi)
	}
}

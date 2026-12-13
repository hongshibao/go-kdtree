package kdtree_test

import (
	"errors"
	"math/rand"
	"sort"
	"testing"

	"github.com/hongshibao/go-kdtree"
)

type EuclideanPoint struct {
	kdtree.PointBase
}

var _ kdtree.Point = (*EuclideanPoint)(nil)

func (p *EuclideanPoint) Distance(other kdtree.Point) float64 {
	var ret float64
	for i := 0; i < p.Dim(); i++ {
		tmp := p.GetValue(i) - other.GetValue(i)
		ret += tmp * tmp
	}
	return ret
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

func equal(p1 kdtree.Point, p2 kdtree.Point) bool {
	for i := 0; i < p1.Dim(); i++ {
		if p1.GetValue(i) != p2.GetValue(i) {
			return false
		}
	}
	return true
}

func checkKNNResult(t *testing.T, ans []kdtree.Point, points ...kdtree.Point) {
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
func mustNew(tb testing.TB, points []kdtree.Point) *kdtree.KDTree {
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
		points := make([]kdtree.Point, 0)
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
		points := make([]kdtree.Point, 0)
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
		points := []kdtree.Point{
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
		points := []kdtree.Point{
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

func randomPoints(r *rand.Rand, n, dim int, grid bool) []kdtree.Point {
	points := make([]kdtree.Point, n)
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
		points[i] = NewEuclideanPoint(vals...)
	}
	return points
}

func bruteForceDistances(points []kdtree.Point, target kdtree.Point, k int) []float64 {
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

func TestKNNMatchesBruteForce(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for iter := 0; iter < 300; iter++ {
		dim := 1 + r.Intn(4)
		n := 1 + r.Intn(200)
		grid := iter%2 == 0
		points := randomPoints(r, n, dim, grid)
		tree := mustNew(t, points)
		for q := 0; q < 20; q++ {
			target := randomPoints(r, 1, dim, grid)[0]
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

func TestKNNEdgeCases(t *testing.T) {
	target := NewEuclideanPoint(0.0, 0.0)
	tree := mustNew(t, []kdtree.Point{NewEuclideanPoint(0.0, 0.0), NewEuclideanPoint(1.0, 1.0)})
	for _, k := range []int{0, -1} {
		if ans := tree.KNN(target, k); ans != nil {
			t.Errorf("KNN with k=%d: expected nil, actual: %v", k, ans)
		}
	}
	if ans := tree.KNN(target, 5); len(ans) != 2 {
		t.Errorf("KNN with k > size: expected 2 points, actual: %v", len(ans))
	}

	for name, empty := range map[string]*kdtree.KDTree{"empty": mustNew(t, nil), "nil": nil} {
		if empty.Dim() != 0 {
			t.Errorf("%s tree: expected Dim 0, actual: %v", name, empty.Dim())
		}
		if ans := empty.KNN(target, 1); ans != nil {
			t.Errorf("%s tree: expected nil, actual: %v", name, ans)
		}
	}
	if tree, err := kdtree.New([]kdtree.Point{}); tree == nil || err != nil {
		t.Errorf("New with no points: got %v, %v; want an empty tree and no error", tree, err)
	}
}

func TestNewDoesNotModifyInput(t *testing.T) {
	points := []kdtree.Point{
		NewEuclideanPoint(5.0), NewEuclideanPoint(4.0), NewEuclideanPoint(3.0),
		NewEuclideanPoint(2.0), NewEuclideanPoint(1.0),
	}
	orig := append([]kdtree.Point(nil), points...)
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
		points []kdtree.Point
		want   error
	}{
		{"zero-dimension points", []kdtree.Point{NewEuclideanPoint(), NewEuclideanPoint()}, kdtree.ErrZeroDimensions},
		{"mixed-dimension points", []kdtree.Point{NewEuclideanPoint(0.0, 0.0), NewEuclideanPoint(0.0, 0.0, 0.0)}, kdtree.ErrDimensionMismatch},
	} {
		tree, err := kdtree.New(c.points)
		if tree != nil || !errors.Is(err, c.want) {
			t.Errorf("%s: got %v, %v; want nil and an error wrapping %v", c.name, tree, err, c.want)
		}
	}

	tree := mustNew(t, []kdtree.Point{NewEuclideanPoint(0.0, 0.0, 0.0), NewEuclideanPoint(1.0, 1.0, 1.0)})
	expectPanicWith(t, "target with wrong dimension", kdtree.ErrDimensionMismatch, func() {
		tree.KNN(NewEuclideanPoint(0.0, 0.0), 1)
	})
}

func TestManyDuplicates(t *testing.T) {
	points := make([]kdtree.Point, 20000)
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
	tree := kdtree.NewKDTree([]kdtree.Point{p2, p1})
	checkKNNResult(t, tree.KNN(NewEuclideanPoint(0.1, 0.1), 2), p1, p2)

	// NewKDTree keeps its old signature, so it panics where New returns an
	// error.
	expectPanicWith(t, "NewKDTree with mixed dimensions", kdtree.ErrDimensionMismatch, func() {
		kdtree.NewKDTree([]kdtree.Point{NewEuclideanPoint(0.0), NewEuclideanPoint(0.0, 0.0)})
	})
}

func BenchmarkNew(b *testing.B) {
	points := randomPoints(rand.New(rand.NewSource(3)), 100000, 3, false)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		mustNew(b, points)
	}
}

func BenchmarkNewDuplicates(b *testing.B) {
	points := make([]kdtree.Point, 20000)
	for i := range points {
		points[i] = NewEuclideanPoint(1.0, 1.0, 1.0)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		mustNew(b, points)
	}
}

func BenchmarkKNN(b *testing.B) {
	tree := mustNew(b, randomPoints(rand.New(rand.NewSource(4)), 100000, 3, false))
	target := NewEuclideanPoint(0.5, 0.5, 0.5)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tree.KNN(target, 10)
	}
}

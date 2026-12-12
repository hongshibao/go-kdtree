package kdtree

import (
	"math/rand"
	"sort"
	"testing"
)

type EuclideanPoint struct {
	PointBase
}

var _ Point = (*EuclideanPoint)(nil)

func (p *EuclideanPoint) Distance(other Point) float64 {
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
		PointBase: NewPointBase(vals),
	}
	return ret
}

func equal(p1 Point, p2 Point) bool {
	for i := 0; i < p1.Dim(); i++ {
		if p1.GetValue(i) != p2.GetValue(i) {
			return false
		}
	}
	return true
}

func checkKNNResult(t *testing.T, ans []Point, points ...Point) {
	if len(ans) != len(points) {
		t.Fatal("KNN result length error")
	}
	for i := 0; i < len(ans); i++ {
		if !equal(ans[i], points[i]) {
			t.Error("KNN results are wrong")
		}
	}
}

func TestKNN(t *testing.T) {
	// case 1
	{
		p1 := NewEuclideanPoint(0.0, 0.0, 0.0)
		p2 := NewEuclideanPoint(0.0, 0.0, 1.0)
		p3 := NewEuclideanPoint(0.0, 1.0, 0.0)
		p4 := NewEuclideanPoint(1.0, 0.0, 0.0)
		points := make([]Point, 0)
		points = append(points, p1)
		points = append(points, p2)
		points = append(points, p3)
		points = append(points, p4)
		tree := NewKDTree(points)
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
		points := make([]Point, 0)
		points = append(points, p1)
		points = append(points, p2)
		points = append(points, p3)
		points = append(points, p4)
		points = append(points, p5)
		points = append(points, p6)
		points = append(points, p7)
		tree := NewKDTree(points)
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
		points := []Point{
			NewEuclideanPoint(0.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 1.0),
			NewEuclideanPoint(0.0, 1.0, 0.0),
			NewEuclideanPoint(1.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 0.1),
			NewEuclideanPoint(1.0, 1.0, 1.0),
			NewEuclideanPoint(0.1, 0.1, 0.1),
		}
		tree := NewKDTree(points)
		ans := tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.0), 7)
		if len(ans) != 7 {
			t.Errorf("expected 7 points, actual: %v", len(ans))
		}
	}
	// case 4
	{
		points := []Point{
			NewEuclideanPoint(0.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 0.0),
			NewEuclideanPoint(0.0, 0.0, 0.0),
		}
		tree := NewKDTree(points)
		ans := tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.0), 3)
		if len(ans) != 3 {
			t.Errorf("expected 3 points, actual: %v", len(ans))
		}
	}
}

func randomPoints(r *rand.Rand, n, dim int, grid bool) []Point {
	points := make([]Point, n)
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

func bruteForceDistances(points []Point, target Point, k int) []float64 {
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
		tree := NewKDTree(points)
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
	tree := NewKDTree([]Point{NewEuclideanPoint(0.0, 0.0), NewEuclideanPoint(1.0, 1.0)})
	for _, k := range []int{0, -1} {
		if ans := tree.KNN(target, k); ans != nil {
			t.Errorf("KNN with k=%d: expected nil, actual: %v", k, ans)
		}
	}
	if ans := tree.KNN(target, 5); len(ans) != 2 {
		t.Errorf("KNN with k > size: expected 2 points, actual: %v", len(ans))
	}

	for name, empty := range map[string]*KDTree{"empty": NewKDTree(nil), "nil": nil} {
		if empty.Dim() != 0 {
			t.Errorf("%s tree: expected Dim 0, actual: %v", name, empty.Dim())
		}
		if ans := empty.KNN(target, 1); ans != nil {
			t.Errorf("%s tree: expected nil, actual: %v", name, ans)
		}
	}
	if NewKDTree([]Point{}) == nil {
		t.Error("NewKDTree with no points returned nil")
	}
}

func TestNewKDTreeDoesNotModifyInput(t *testing.T) {
	points := []Point{
		NewEuclideanPoint(5.0), NewEuclideanPoint(4.0), NewEuclideanPoint(3.0),
		NewEuclideanPoint(2.0), NewEuclideanPoint(1.0),
	}
	orig := append([]Point(nil), points...)
	NewKDTree(points)
	for i := range points {
		if points[i] != orig[i] {
			t.Fatalf("input slice was reordered at index %d", i)
		}
	}
}

func expectPanic(t *testing.T, name string, f func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s: expected a panic", name)
		}
	}()
	f()
}

func TestDimensionChecks(t *testing.T) {
	expectPanic(t, "zero-dimension points", func() {
		NewKDTree([]Point{NewEuclideanPoint(), NewEuclideanPoint()})
	})
	expectPanic(t, "mixed-dimension points", func() {
		NewKDTree([]Point{NewEuclideanPoint(0.0, 0.0), NewEuclideanPoint(0.0, 0.0, 0.0)})
	})
	tree := NewKDTree([]Point{NewEuclideanPoint(0.0, 0.0, 0.0), NewEuclideanPoint(1.0, 1.0, 1.0)})
	expectPanic(t, "target with wrong dimension", func() {
		tree.KNN(NewEuclideanPoint(0.0, 0.0), 1)
	})
}

func TestSelectKth(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for iter := 0; iter < 500; iter++ {
		n := 1 + r.Intn(50)
		points := randomPoints(r, n, 1, iter%2 == 0)
		k := r.Intn(n)
		selectKth(points, k, 0)
		kth := points[k].GetValue(0)
		for i, p := range points {
			v := p.GetValue(0)
			if (i < k && v > kth) || (i > k && v < kth) {
				t.Fatalf("n=%d k=%d: points[%d]=%v is on the wrong side of %v", n, k, i, v, kth)
			}
		}
	}
}

func TestManyDuplicates(t *testing.T) {
	points := make([]Point, 20000)
	for i := range points {
		points[i] = NewEuclideanPoint(1.0, 1.0, 1.0)
	}
	points[123] = NewEuclideanPoint(0.0, 0.0, 0.0)
	tree := NewKDTree(points)
	ans := tree.KNN(NewEuclideanPoint(0.0, 0.0, 0.0), 2)
	checkKNNResult(t, ans, points[123], points[0])
}

func BenchmarkNewKDTree(b *testing.B) {
	points := randomPoints(rand.New(rand.NewSource(3)), 100000, 3, false)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		NewKDTree(points)
	}
}

func BenchmarkNewKDTreeDuplicates(b *testing.B) {
	points := make([]Point, 20000)
	for i := range points {
		points[i] = NewEuclideanPoint(1.0, 1.0, 1.0)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		NewKDTree(points)
	}
}

func BenchmarkKNN(b *testing.B) {
	tree := NewKDTree(randomPoints(rand.New(rand.NewSource(4)), 100000, 3, false))
	target := NewEuclideanPoint(0.5, 0.5, 0.5)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tree.KNN(target, 10)
	}
}

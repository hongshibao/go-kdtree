package kdtree

import (
	"math"
	"math/rand"
	"testing"
)

// scalar is a 1-dimensional Point, so selectKth can be tested from inside the
// package without the public test helpers.
type scalar float64

func (s scalar) Dim() int                 { return 1 }
func (s scalar) GetValue(dim int) float64 { return float64(s) }
func (s scalar) Distance(p Point) float64 { return math.Abs(float64(s) - p.GetValue(0)) }
func (s scalar) PlaneDistance(val float64, dim int) float64 {
	return math.Abs(float64(s) - val)
}

func TestSelectKth(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for iter := 0; iter < 500; iter++ {
		n := 1 + r.Intn(50)
		points := make([]Point, n)
		for i := range points {
			if iter%2 == 0 {
				// Few distinct values, so many points are equal.
				points[i] = scalar(r.Intn(4))
			} else {
				points[i] = scalar(r.Float64())
			}
		}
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

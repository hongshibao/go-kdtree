package kdtree_test

import (
	"errors"
	"fmt"
	"log"

	"github.com/hongshibao/go-kdtree"
)

// Place is a named location on a flat map. Distance returns the squared
// Euclidean distance, so a radius passed to Within must be squared too.
type Place struct {
	Name string
	X, Y float64
}

func (p Place) Dim() int { return 2 }

func (p Place) GetValue(dim int) float64 {
	if dim == 0 {
		return p.X
	}
	return p.Y
}

func (p Place) Distance(other Place) float64 {
	dx, dy := p.X-other.X, p.Y-other.Y
	return dx*dx + dy*dy
}

func (p Place) PlaneDistance(val float64, dim int) float64 {
	d := p.GetValue(dim) - val
	return d * d
}

var places = []Place{
	{"library", 1, 1},
	{"station", 4, 0},
	{"park", 2, 3},
	{"museum", 6, 5},
	{"cafe", 1, 2},
}

func Example() {
	tree, err := kdtree.New(places)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(tree.Len(), "places")

	// KNN returns []Place, so each result's Name is available directly.
	for _, p := range tree.KNN(Place{X: 0, Y: 0}, 2) {
		fmt.Println(p.Name)
	}
	// Output:
	// 5 places
	// library
	// cafe
}

func ExampleKDTree_Within() {
	tree, err := kdtree.New(places)
	if err != nil {
		log.Fatal(err)
	}
	// Places within distance 4 of the origin, nearest first. Place's
	// Distance is squared, so the radius is too. The station is exactly 4
	// away and is included.
	for _, p := range tree.Within(Place{X: 0, Y: 0}, 4*4) {
		fmt.Println(p.Name)
	}
	// Output:
	// library
	// cafe
	// park
	// station
}

func ExampleKDTree_InBox() {
	tree, err := kdtree.New(places)
	if err != nil {
		log.Fatal(err)
	}
	// Places with 0 <= X <= 3 and 0 <= Y <= 3. The park is on the box's
	// top edge and is included. InBox returns them in no particular order.
	for _, p := range tree.InBox([]float64{0, 0}, []float64{3, 3}) {
		fmt.Println(p.Name)
	}
	// Unordered output:
	// library
	// park
	// cafe
}

// Vector is a point of any dimension, with the squared Euclidean distance.
type Vector []float64

func (v Vector) Dim() int                 { return len(v) }
func (v Vector) GetValue(dim int) float64 { return v[dim] }

func (v Vector) Distance(other Vector) float64 {
	var sum float64
	for i := range v {
		d := v[i] - other[i]
		sum += d * d
	}
	return sum
}

func (v Vector) PlaneDistance(val float64, dim int) float64 {
	d := v[dim] - val
	return d * d
}

func ExampleNew() {
	// All points in a tree must have the same dimension.
	_, err := kdtree.New([]Vector{{0, 0}, {1, 1, 1}})
	fmt.Println(err)
	fmt.Println(errors.Is(err, kdtree.ErrDimensionMismatch))
	// Output:
	// kdtree: dimension mismatch: point 1 has 3 dimensions, point 0 has 2
	// true
}

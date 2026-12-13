# KDTree
[![Go Reference](https://pkg.go.dev/badge/github.com/hongshibao/go-kdtree.svg)](https://pkg.go.dev/github.com/hongshibao/go-kdtree)
[![Maintainability](https://api.codeclimate.com/v1/badges/68ed481fb60be91970b8/maintainability)](https://codeclimate.com/github/hongshibao/go-kdtree/maintainability)

Golang implementation of KD tree (https://en.wikipedia.org/wiki/K-d_tree) data structure

API documentation, with runnable examples, is on [pkg.go.dev](https://pkg.go.dev/github.com/hongshibao/go-kdtree).

## Getting started

Use go tool to install the package in your packages tree:
```
go get github.com/hongshibao/go-kdtree
```
Then you can use it in import section of your Go programs:
```go
import "github.com/hongshibao/go-kdtree"
```
The package name is ```kdtree```.

## Basic example

First you need a point type that satisfies the ```Point``` constraint:
```go
type Point[P any] interface {
	// Return the total number of dimensions
	Dim() int
	// Return the value X_{dim}, dim is started from 0
	GetValue(dim int) float64
	// Return the distance between two points
	Distance(other P) float64
	// Return the distance between the point and the plane X_{dim}=val.
	// It must use the same units as Distance (e.g. both squared) and must
	// never exceed the Distance to any point on the other side of the plane,
	// otherwise KNN may return wrong results.
	PlaneDistance(val float64, dim int) float64
}
```
```P``` is your point type itself, so ```Distance``` receives another point of your type. Here is an example with square of Euclidean distance as the ```Distance``` definition. Together with the next code block, it forms a complete program:
```go
package main

import (
	"fmt"
	"log"

	"github.com/hongshibao/go-kdtree"
)

type EuclideanPoint struct {
	Vec []float64
}

func (p EuclideanPoint) Dim() int {
	return len(p.Vec)
}

func (p EuclideanPoint) GetValue(dim int) float64 {
	return p.Vec[dim]
}

func (p EuclideanPoint) Distance(other EuclideanPoint) float64 {
	var ret float64
	for i := range p.Vec {
		tmp := p.Vec[i] - other.Vec[i]
		ret += tmp * tmp
	}
	return ret
}

func (p EuclideanPoint) PlaneDistance(val float64, dim int) float64 {
	tmp := p.Vec[dim] - val
	return tmp * tmp
}
```
Now you can create KD-tree from a list of points and get a list of k nearest neighbours for a target point:
```go
func NewEuclideanPoint(vals ...float64) EuclideanPoint {
	return EuclideanPoint{Vec: vals}
}

func main() {
	points := []EuclideanPoint{
		NewEuclideanPoint(0.0, 0.0, 0.0),
		NewEuclideanPoint(0.0, 0.0, 1.0),
		NewEuclideanPoint(0.0, 1.0, 0.0),
		NewEuclideanPoint(1.0, 0.0, 0.0),
	}
	tree, err := kdtree.New(points)
	if err != nil {
		log.Fatal(err)
	}
	targetPoint := NewEuclideanPoint(0.0, 0.0, 0.1)
	neighbours := tree.KNN(targetPoint, 2) // []EuclideanPoint
	for idx, p := range neighbours {
		fmt.Printf("Point %d: %v\n", idx, p.Vec)
	}
}
```
The returned k nearest neighbours are sorted by their distance with the target point.

Pointer types work too: give the methods pointer receivers and write ```Distance(other *EuclideanPoint)```. Value types save a pointer hop per point, which can make queries a little faster. A tree holds a single point type; to mix several, use an interface type as the point type:
```go
type AnyPoint interface {
	kdtree.Point[AnyPoint]
}
```

## More queries

Besides ```KNN```, a tree can find all points within a distance of a target, all points inside an axis-aligned box, and report how many points it holds:
```go
func moreQueries(tree *kdtree.KDTree[EuclideanPoint], target EuclideanPoint) {
	// Points within distance 0.5 of target, nearest first. The radius is in
	// the same units as Distance, so it is squared for this EuclideanPoint.
	nearby := tree.Within(target, 0.5*0.5)

	// Points p with 0 <= p.Vec[i] <= 0.5 in every dimension, in no
	// particular order.
	inBox := tree.InBox([]float64{0, 0, 0}, []float64{0.5, 0.5, 0.5})

	fmt.Println(len(nearby), len(inBox), tree.Len())
}
```
Both boundaries are inclusive: a point exactly at the radius, or on a face of the box, is returned.

## Upgrading from v0.1.0

v0.2.0 makes the tree generic over your point type:
- Change ```Distance(other kdtree.Point)``` to take your own type, for example ```Distance(other *EuclideanPoint)```.
- Pass ```kdtree.New``` a slice of your type, such as ```[]*EuclideanPoint```, instead of ```[]kdtree.Point```.
- ```KNN``` returns ```[]*EuclideanPoint```, so the type assertions on its results can go.
- Write the tree's type as ```*kdtree.KDTree[*EuclideanPoint]```.

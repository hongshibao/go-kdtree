package kdtree

import (
	"container/heap"
	"errors"
	"fmt"
	"math/rand"
	"sort"
)

var (
	// ErrZeroDimensions is returned by New when the points have no
	// dimensions.
	ErrZeroDimensions = errors.New("kdtree: points must have at least 1 dimension")
	// ErrDimensionMismatch is returned by New when the points differ in
	// dimension. KNN panics with an error wrapping it when the target's
	// dimension differs from the tree's.
	ErrDimensionMismatch = errors.New("kdtree: dimension mismatch")
)

// Point represents a point in an n-dimensional space with a distance
// definition.
type Point interface {
	// Return the total number of dimensions
	Dim() int
	// Return the value X_{dim}, dim is started from 0
	GetValue(dim int) float64
	// Return the distance between two points
	Distance(p Point) float64
	// Return the distance between the point and the plane X_{dim}=val.
	// It must use the same units as Distance (e.g. both squared) and must
	// never exceed the Distance to any point on the other side of the plane,
	// otherwise KNN may return wrong results.
	PlaneDistance(val float64, dim int) float64
}

// PointBase implements Dim and GetValue on top of a []float64. Embed it in
// your own type and implement Distance and PlaneDistance to get a Point.
type PointBase struct {
	Vec []float64
}

// Dim implements Dim in the Point interface. It returns len(b.Vec).
func (b PointBase) Dim() int {
	return len(b.Vec)
}

// GetValue implements GetValue in the Point interface. It returns b.Vec[dim].
func (b PointBase) GetValue(dim int) float64 {
	return b.Vec[dim]
}

// NewPointBase creates a PointBase holding a copy of vals.
func NewPointBase(vals []float64) PointBase {
	ret := PointBase{}
	for _, val := range vals {
		ret.Vec = append(ret.Vec, val)
	}
	return ret
}

type kdTreeNode struct {
	axis           int
	splittingPoint Point
	leftChild      *kdTreeNode
	rightChild     *kdTreeNode
}

// KDTree is a KD tree that answers k-nearest-neighbour queries over a fixed
// set of points. Create one with New.
type KDTree struct {
	root *kdTreeNode
	dim  int
	size int
}

// Dim returns the number of dimensions of the tree's points, or 0 if the tree
// is empty.
func (t *KDTree) Dim() int {
	if t == nil {
		return 0
	}
	return t.dim
}

// KNN returns the k points nearest to target, sorted by increasing distance.
// It returns all points if the tree holds fewer than k, and nil if k <= 0 or
// the tree is empty.
//
// A target whose dimension differs from the tree's is a programming error, so
// KNN panics with an error wrapping ErrDimensionMismatch. Callers handling
// untrusted input can compare target.Dim() with the tree's Dim first.
func (t *KDTree) KNN(target Point, k int) []Point {
	if t == nil || t.root == nil || k <= 0 {
		return nil
	}
	if d := target.Dim(); d != t.dim {
		panic(fmt.Errorf("%w: target has %d dimensions, tree has %d", ErrDimensionMismatch, d, t.dim))
	}
	if k > t.size {
		k = t.size
	}
	hp := make(kNNHeapHelper, 0, k)
	search(t.root, &hp, target, k)
	sort.Slice(hp, func(i, j int) bool { return hp[i].distance < hp[j].distance })
	ret := make([]Point, len(hp))
	for i := range hp {
		ret[i] = hp[i].point
	}
	return ret
}

// search visits the subtree rooted at p, nearer side first, keeping the k
// closest points seen so far in hp (a max-heap on distance).
func search(p *kdTreeNode, hp *kNNHeapHelper, target Point, k int) {
	if p == nil {
		return
	}
	split := p.splittingPoint.GetValue(p.axis)
	near, far := p.leftChild, p.rightChild
	if target.GetValue(p.axis) >= split {
		near, far = far, near
	}
	search(near, hp, target, k)
	dist := target.Distance(p.splittingPoint)
	if len(*hp) < k {
		*hp = append(*hp, kNNHeapNode{point: p.splittingPoint, distance: dist})
		heap.Fix(hp, len(*hp)-1)
	} else if dist < (*hp)[0].distance {
		(*hp)[0] = kNNHeapNode{point: p.splittingPoint, distance: dist}
		heap.Fix(hp, 0)
	}
	// Points on the far side are at least PlaneDistance away, so they can
	// only enter the heap if that is less than the current k-th distance.
	if len(*hp) < k || target.PlaneDistance(split, p.axis) < (*hp)[0].distance {
		search(far, hp, target, k)
	}
}

// New builds a tree from points. The points slice is not modified. An empty
// points slice gives an empty tree.
//
// New returns an error wrapping ErrZeroDimensions if the points have no
// dimensions, or ErrDimensionMismatch if they differ in dimension.
func New(points []Point) (*KDTree, error) {
	if len(points) == 0 {
		return &KDTree{}, nil
	}
	dim := points[0].Dim()
	if dim <= 0 {
		return nil, fmt.Errorf("%w, got %d", ErrZeroDimensions, dim)
	}
	for i, p := range points {
		if d := p.Dim(); d != dim {
			return nil, fmt.Errorf("%w: point %d has %d dimensions, point 0 has %d", ErrDimensionMismatch, i, d, dim)
		}
	}
	pts := make([]Point, len(points))
	copy(pts, points)
	return &KDTree{
		root: createKDTree(pts, 0, dim),
		dim:  dim,
		size: len(pts),
	}, nil
}

// NewKDTree is like New but panics instead of returning an error.
//
// Deprecated: Use New instead.
func NewKDTree(points []Point) *KDTree {
	t, err := New(points)
	if err != nil {
		panic(err)
	}
	return t
}

func createKDTree(points []Point, depth int, dim int) *kdTreeNode {
	if len(points) == 0 {
		return nil
	}
	axis := depth % dim
	mid := len(points) / 2
	selectKth(points, mid, axis)
	return &kdTreeNode{
		axis:           axis,
		splittingPoint: points[mid],
		leftChild:      createKDTree(points[:mid], depth+1, dim),
		rightChild:     createKDTree(points[mid+1:], depth+1, dim),
	}
}

// selectKth reorders points so that points[k] holds the value it would hold
// if points were sorted on axis, with no larger value before it and no
// smaller value after it. It uses a three-way partition so that values equal
// to the pivot are settled in one pass; inputs with many duplicates would
// otherwise take quadratic time.
func selectKth(points []Point, k int, axis int) {
	lo, hi := 0, len(points)-1
	for lo < hi {
		pivot := points[lo+rand.Intn(hi-lo+1)].GetValue(axis)
		// Partition [lo, hi] into [lo, lt) < pivot, [lt, gt] == pivot and
		// (gt, hi] > pivot.
		lt, i, gt := lo, lo, hi
		for i <= gt {
			v := points[i].GetValue(axis)
			switch {
			case v < pivot:
				points[lt], points[i] = points[i], points[lt]
				lt++
				i++
			case v > pivot:
				points[i], points[gt] = points[gt], points[i]
				gt--
			default:
				i++
			}
		}
		switch {
		case k < lt:
			hi = lt - 1
		case k > gt:
			lo = gt + 1
		default:
			return
		}
	}
}

type kNNHeapNode struct {
	point    Point
	distance float64
}

type kNNHeapHelper []kNNHeapNode

func (h kNNHeapHelper) Len() int {
	return len(h)
}

func (h kNNHeapHelper) Less(i, j int) bool {
	return h[i].distance > h[j].distance
}

func (h kNNHeapHelper) Swap(i, j int) {
	h[i], h[j] = h[j], h[i]
}

func (h *kNNHeapHelper) Push(x interface{}) {
	*h = append(*h, x.(kNNHeapNode))
}

func (h *kNNHeapHelper) Pop() interface{} {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[0 : n-1]
	return item
}

package kdtree

import (
	"cmp"
	"errors"
	"fmt"
	"math/rand"
	"slices"
)

var (
	// ErrZeroDimensions is returned by New when the points have no
	// dimensions.
	ErrZeroDimensions = errors.New("kdtree: points must have at least 1 dimension")
	// ErrDimensionMismatch is returned by New when the points differ in
	// dimension. KNN, Within and InBox panic with an error wrapping it when
	// their query's dimension differs from the tree's.
	ErrDimensionMismatch = errors.New("kdtree: dimension mismatch")
)

// Point is the constraint on the point types a KDTree holds: a point in an
// n-dimensional space with a distance definition. P is the point type itself,
// so a type T satisfies it when its Distance method takes another T, for
// example:
//
//	func (p *MyPoint) Distance(other *MyPoint) float64
//
// One tree holds one point type. To mix types in one tree, use an interface
// type as P, such as type AnyPoint interface{ Point[AnyPoint] }.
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

type kdTreeNode[P any] struct {
	axis           int
	splittingPoint P
	leftChild      *kdTreeNode[P]
	rightChild     *kdTreeNode[P]
}

// KDTree is a KD tree that answers k-nearest-neighbour queries over a fixed
// set of points of type P. Create one with New.
type KDTree[P Point[P]] struct {
	root *kdTreeNode[P]
	dim  int
	size int
}

// Dim returns the number of dimensions of the tree's points, or 0 if the tree
// is empty.
func (t *KDTree[P]) Dim() int {
	if t == nil {
		return 0
	}
	return t.dim
}

// Len returns the number of points in the tree.
func (t *KDTree[P]) Len() int {
	if t == nil {
		return 0
	}
	return t.size
}

// checkDim panics with an error wrapping ErrDimensionMismatch if a query's
// dimension d differs from the tree's. what names the query argument.
func (t *KDTree[P]) checkDim(what string, d int) {
	if d != t.dim {
		panic(fmt.Errorf("%w: %s has %d dimensions, tree has %d", ErrDimensionMismatch, what, d, t.dim))
	}
}

// sortedPoints returns the points of nodes in order of increasing distance,
// or nil if there are none.
func sortedPoints[P any](nodes []kNNHeapNode[P]) []P {
	if len(nodes) == 0 {
		return nil
	}
	slices.SortFunc(nodes, func(a, b kNNHeapNode[P]) int { return cmp.Compare(a.distance, b.distance) })
	ret := make([]P, len(nodes))
	for i := range nodes {
		ret[i] = nodes[i].point
	}
	return ret
}

// KNN returns the k points nearest to target, sorted by increasing distance.
// It returns all points if the tree holds fewer than k, and nil if k <= 0 or
// the tree is empty.
//
// A target whose dimension differs from the tree's is a programming error, so
// KNN panics with an error wrapping ErrDimensionMismatch. Callers handling
// untrusted input can compare target.Dim() with the tree's Dim first.
func (t *KDTree[P]) KNN(target P, k int) []P {
	if t == nil || t.root == nil || k <= 0 {
		return nil
	}
	t.checkDim("target", target.Dim())
	k = min(k, t.size)
	h := make(kNNHeap[P], 0, k)
	search(t.root, &h, target, k)
	return sortedPoints(h)
}

// search visits the subtree rooted at p, nearer side first, keeping the k
// closest points seen so far in h (a max-heap on distance).
func search[P Point[P]](p *kdTreeNode[P], h *kNNHeap[P], target P, k int) {
	if p == nil {
		return
	}
	split := p.splittingPoint.GetValue(p.axis)
	near, far := p.leftChild, p.rightChild
	if target.GetValue(p.axis) >= split {
		near, far = far, near
	}
	search(near, h, target, k)
	dist := target.Distance(p.splittingPoint)
	if len(*h) < k {
		*h = append(*h, kNNHeapNode[P]{point: p.splittingPoint, distance: dist})
		h.up(len(*h) - 1)
	} else if dist < (*h)[0].distance {
		(*h)[0] = kNNHeapNode[P]{point: p.splittingPoint, distance: dist}
		h.down(0)
	}
	// Points on the far side are at least PlaneDistance away, so they can
	// only enter the heap if that is less than the current k-th distance.
	if len(*h) < k || target.PlaneDistance(split, p.axis) < (*h)[0].distance {
		search(far, h, target, k)
	}
}

// Within returns the points whose Distance from target is at most r, sorted by
// increasing distance, or nil if there are none.
//
// r is in the same units as Distance: if Distance returns the squared
// Euclidean distance, pass the square of the radius.
//
// Like KNN, Within panics with an error wrapping ErrDimensionMismatch if
// target's dimension differs from the tree's.
func (t *KDTree[P]) Within(target P, r float64) []P {
	if t == nil || t.root == nil {
		return nil
	}
	t.checkDim("target", target.Dim())
	var found []kNNHeapNode[P]
	within(t.root, target, r, &found)
	return sortedPoints(found)
}

// within appends to found the points in the subtree rooted at p whose
// distance from target is at most r.
func within[P Point[P]](p *kdTreeNode[P], target P, r float64, found *[]kNNHeapNode[P]) {
	if p == nil {
		return
	}
	split := p.splittingPoint.GetValue(p.axis)
	near, far := p.leftChild, p.rightChild
	if target.GetValue(p.axis) >= split {
		near, far = far, near
	}
	within(near, target, r, found)
	if dist := target.Distance(p.splittingPoint); dist <= r {
		*found = append(*found, kNNHeapNode[P]{point: p.splittingPoint, distance: dist})
	}
	// Points on the far side are at least PlaneDistance away.
	if target.PlaneDistance(split, p.axis) <= r {
		within(far, target, r, found)
	}
}

// InBox returns the points p with lo[i] <= p.GetValue(i) <= hi[i] in every
// dimension i, in no particular order, or nil if there are none.
//
// InBox panics with an error wrapping ErrDimensionMismatch if lo or hi has a
// different length from the tree's dimension.
func (t *KDTree[P]) InBox(lo, hi []float64) []P {
	if t == nil || t.root == nil {
		return nil
	}
	t.checkDim("lo", len(lo))
	t.checkDim("hi", len(hi))
	var found []P
	inBox(t.root, lo, hi, &found)
	return found
}

// inBox appends to found the points in the subtree rooted at p that lie in
// the box [lo, hi]. A subtree holds values no greater than its node's split
// value on the left and no smaller on the right, so a side is skipped when the
// box lies wholly beyond the split value. The comparisons are written so that
// a NaN bound matches nothing.
func inBox[P Point[P]](p *kdTreeNode[P], lo, hi []float64, found *[]P) {
	if p == nil {
		return
	}
	split := p.splittingPoint.GetValue(p.axis)
	if lo[p.axis] <= split {
		inBox(p.leftChild, lo, hi, found)
	}
	inside := true
	for i := range lo {
		if v := p.splittingPoint.GetValue(i); !(lo[i] <= v && v <= hi[i]) {
			inside = false
			break
		}
	}
	if inside {
		*found = append(*found, p.splittingPoint)
	}
	if hi[p.axis] >= split {
		inBox(p.rightChild, lo, hi, found)
	}
}

// New builds a tree from points. The points slice is not modified. An empty
// points slice gives an empty tree.
//
// New returns an error wrapping ErrZeroDimensions if the points have no
// dimensions, or ErrDimensionMismatch if they differ in dimension.
func New[P Point[P]](points []P) (*KDTree[P], error) {
	if len(points) == 0 {
		return &KDTree[P]{}, nil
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
	pts := slices.Clone(points)
	return &KDTree[P]{
		root: createKDTree(pts, 0, dim),
		dim:  dim,
		size: len(pts),
	}, nil
}

// NewKDTree is like New but panics instead of returning an error.
//
// Deprecated: Use New instead.
func NewKDTree[P Point[P]](points []P) *KDTree[P] {
	t, err := New(points)
	if err != nil {
		panic(err)
	}
	return t
}

func createKDTree[P Point[P]](points []P, depth int, dim int) *kdTreeNode[P] {
	if len(points) == 0 {
		return nil
	}
	axis := depth % dim
	mid := len(points) / 2
	selectKth(points, mid, axis)
	return &kdTreeNode[P]{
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
func selectKth[P Point[P]](points []P, k int, axis int) {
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

type kNNHeapNode[P any] struct {
	point    P
	distance float64
}

// kNNHeap is a max-heap on distance. It is hand-written rather than built on
// container/heap, which would box every node in an interface.
type kNNHeap[P any] []kNNHeapNode[P]

// up moves node i towards the root until its parent is no closer.
func (h kNNHeap[P]) up(i int) {
	for i > 0 {
		parent := (i - 1) / 2
		if h[parent].distance >= h[i].distance {
			return
		}
		h[parent], h[i] = h[i], h[parent]
		i = parent
	}
}

// down moves node i away from the root until neither child is farther.
func (h kNNHeap[P]) down(i int) {
	for {
		largest := i
		if l := 2*i + 1; l < len(h) && h[l].distance > h[largest].distance {
			largest = l
		}
		if r := 2*i + 2; r < len(h) && h[r].distance > h[largest].distance {
			largest = r
		}
		if largest == i {
			return
		}
		h[i], h[largest] = h[largest], h[i]
		i = largest
	}
}

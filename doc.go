// Package kdtree implements a k-d tree: a binary tree that splits points in
// k-dimensional space along one axis per level, so that nearest-neighbour and
// range queries can skip most of the points.
//
// A tree holds points of a single type P that you define. P must satisfy the
// [Point] constraint: it reports its coordinates through Dim and GetValue, and
// defines the distance between two points (Distance) and from a point to an
// axis-aligned plane (PlaneDistance). Build a tree with [New], then query it:
//
//   - [KDTree.KNN] returns the k points nearest to a target.
//   - [KDTree.Within] returns the points within a distance of a target.
//   - [KDTree.InBox] returns the points inside an axis-aligned box.
//
// Distances are in whatever units Distance returns. Returning the squared
// Euclidean distance saves a square root per point, but then the radius passed
// to Within must be squared too.
//
// A tree cannot be changed once New returns it, and queries do not modify it,
// so one tree can serve queries from many goroutines at once. The points
// themselves must not change while they are in a tree: with a pointer type
// such as *MyPoint, changing a point's coordinates after New breaks the tree.
package kdtree

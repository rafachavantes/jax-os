package core

import (
	"context"
	"sync"
	"time"
)

type flight[V any] struct {
	done      chan struct{}
	val       V
	err       error
	cancelled bool
	genGlobal uint64
	genKey    uint64
}

type cacheEntry[V any] struct {
	val        V
	expiresAt  time.Time
	insertedAt time.Time
}

// SingleFlightCache coalesces concurrent computes per key, caches successful
// results for a TTL, and fences in-flight flights against Invalidate/Clear so
// a pre-invalidation flight can never repopulate the cache.
type SingleFlightCache[K comparable, V any] struct {
	mu             sync.Mutex
	ttl            time.Duration
	maxEntries     int
	now            func() time.Time
	globalGen      uint64
	keyGen         map[K]uint64
	entries        map[K]cacheEntry[V]
	inFlight       map[K]*flight[V]
	onWaiterJoined func()
}

func NewSingleFlightCache[K comparable, V any](ttl time.Duration, maxEntries int) *SingleFlightCache[K, V] {
	return NewSingleFlightCacheWithClock[K, V](ttl, maxEntries, time.Now)
}

func NewSingleFlightCacheWithClock[K comparable, V any](ttl time.Duration, maxEntries int, now func() time.Time) *SingleFlightCache[K, V] {
	return &SingleFlightCache[K, V]{
		ttl:        ttl,
		maxEntries: maxEntries,
		now:        now,
		keyGen:     make(map[K]uint64),
		entries:    make(map[K]cacheEntry[V]),
		inFlight:   make(map[K]*flight[V]),
	}
}

func (c *SingleFlightCache[K, V]) GetOrCompute(ctx context.Context, key K, compute func(context.Context) (V, error)) (V, error) {
	for {
		c.mu.Lock()
		if e, ok := c.entries[key]; ok && c.now().Before(e.expiresAt) {
			c.mu.Unlock()
			return e.val, nil
		}
		if f, ok := c.inFlight[key]; ok {
			hook := c.onWaiterJoined
			c.mu.Unlock()
			if hook != nil {
				hook()
			}
			select {
			case <-f.done:
				if f.cancelled {
					continue
				}
				return f.val, f.err
			case <-ctx.Done():
				var zero V
				return zero, ctx.Err()
			}
		}
		f := &flight[V]{
			done:      make(chan struct{}),
			genGlobal: c.globalGen,
			genKey:    c.keyGen[key],
		}
		c.inFlight[key] = f
		c.mu.Unlock()
		return c.lead(ctx, key, f, compute)
	}
}

func (c *SingleFlightCache[K, V]) lead(ctx context.Context, key K, f *flight[V], compute func(context.Context) (V, error)) (val V, err error) {
	completed := false
	defer func() {
		if completed {
			return
		}
		c.mu.Lock()
		if c.inFlight[key] == f {
			delete(c.inFlight, key)
		}
		f.cancelled = true
		c.mu.Unlock()
		close(f.done)
	}()

	val, err = compute(ctx)
	completed = true

	c.mu.Lock()
	if c.inFlight[key] == f {
		delete(c.inFlight, key)
	}
	if err != nil && ctx.Err() != nil {
		// The leader's own cancellation must not be inherited by waiters;
		// they loop and elect a fresh leader.
		f.cancelled = true
	} else {
		f.val = val
		f.err = err
		if err == nil && c.globalGen == f.genGlobal && c.keyGen[key] == f.genKey {
			now := c.now()
			c.entries[key] = cacheEntry[V]{val: val, expiresAt: now.Add(c.ttl), insertedAt: now}
			c.evictLocked()
		}
	}
	c.mu.Unlock()
	close(f.done)
	return val, err
}

func (c *SingleFlightCache[K, V]) evictLocked() {
	if c.maxEntries <= 0 || len(c.entries) <= c.maxEntries {
		return
	}
	now := c.now()
	for k, e := range c.entries {
		if len(c.entries) <= c.maxEntries {
			return
		}
		if !now.Before(e.expiresAt) {
			delete(c.entries, k)
		}
	}
	for len(c.entries) > c.maxEntries {
		var oldestKey K
		var oldest time.Time
		first := true
		for k, e := range c.entries {
			if first || e.insertedAt.Before(oldest) {
				oldestKey, oldest, first = k, e.insertedAt, false
			}
		}
		delete(c.entries, oldestKey)
	}
}

// Invalidate removes the cached entry and any joinable flight for key, and
// fences the pre-invalidation flight so it cannot store its result.
func (c *SingleFlightCache[K, V]) Invalidate(key K) {
	c.mu.Lock()
	delete(c.entries, key)
	delete(c.inFlight, key)
	c.keyGen[key]++
	c.mu.Unlock()
}

// Clear drops every entry, flight, and per-key generation, and bumps the
// global generation.
func (c *SingleFlightCache[K, V]) Clear() {
	c.mu.Lock()
	clear(c.entries)
	clear(c.inFlight)
	clear(c.keyGen)
	c.globalGen++
	c.mu.Unlock()
}

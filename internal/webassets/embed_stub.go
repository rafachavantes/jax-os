//go:build !embedweb

package webassets

import "io/fs"

// EmbeddedFS is nil in default builds: jaxos serve has no bundled SPA unless the
// binary is built with -tags embedweb after pnpm build:web:embed.
func EmbeddedFS() fs.FS {
	return nil
}

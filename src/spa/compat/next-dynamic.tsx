import { Suspense, lazy } from "react";
import type { ComponentType, ReactElement } from "react";

type LoaderResult<P> = ComponentType<P> | { default: ComponentType<P> };

function isDefaultExportModule<P>(
  loaded: LoaderResult<P>,
): loaded is { default: ComponentType<P> } {
  return typeof loaded === "object" && loaded !== null && "default" in loaded;
}

// Next-compatible dynamic adapter: React.lazy + Suspense, accepting both a module with a
// default export and a named-export loader (e.g. import(...).then(mod => mod.DiffEditor),
// including React.memo / React.forwardRef exotic components).
export default function dynamic<P extends object = Record<string, never>>(
  loader: () => Promise<LoaderResult<P>>,
  _opts?: { ssr?: boolean },
): ComponentType<P> {
  const Lazy = lazy(async () => {
    const loaded = await loader();
    if (isDefaultExportModule(loaded)) {
      return loaded;
    }
    return { default: loaded };
  });

  function DynamicComponent(props: P): ReactElement {
    const Component = Lazy as ComponentType<P>;
    return (
      <Suspense fallback={null}>
        <Component {...props} />
      </Suspense>
    );
  }

  return DynamicComponent;
}

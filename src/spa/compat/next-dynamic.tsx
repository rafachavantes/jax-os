import { Suspense, lazy } from "react";
import type { ComponentType, ReactElement } from "react";

type LoaderResult = ComponentType<Record<string, unknown>> | { default: ComponentType<Record<string, unknown>> };

// Next-compatible dynamic adapter: React.lazy + Suspense, accepting both a module with a
// default export and a named-export loader (e.g. import(...).then(mod => mod.DiffEditor)).
export default function dynamic<P extends Record<string, unknown> = Record<string, never>>(
  loader: () => Promise<LoaderResult>,
  _opts?: { ssr?: boolean },
): ComponentType<P> {
  const Lazy = lazy(async () => {
    const loaded = await loader();
    if (typeof loaded === "function") {
      return { default: loaded as ComponentType<Record<string, unknown>> };
    }
    return loaded as { default: ComponentType<Record<string, unknown>> };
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

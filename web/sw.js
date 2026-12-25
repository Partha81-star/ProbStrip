// Adds the two headers that make the page "cross-origin isolated", which browsers
// require before WebAssembly may use several CPU threads. Static hosts such as
// GitHub Pages can't set response headers, so this worker sets them instead.
// It caches nothing: every request still goes to the network as before.

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const { request } = event;
  // The site loads nothing from other servers; leave anything unexpected alone.
  if (new URL(request.url).origin !== self.location.origin) return;
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;
  event.respondWith(
    fetch(request).then((response) => {
      // Redirects and opaque responses can't be rebuilt; pass them through.
      if (response.status === 0 || response.type === "opaqueredirect") return response;
      const headers = new Headers(response.headers);
      headers.set("Cross-Origin-Opener-Policy", "same-origin");
      headers.set("Cross-Origin-Embedder-Policy", "require-corp");
      return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
    }),
  );
});

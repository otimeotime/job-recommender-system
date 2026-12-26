import 'vue-router'

declare module 'vue-router' {
  interface RouteMeta {
    heading?: string
    sub?: string
  }
}

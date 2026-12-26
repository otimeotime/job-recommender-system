// Theme colors passed to chart option builders (read from the CSS tokens by EChart.vue).
export interface ChartColors {
  series: string // single-series ink (the theme's primary)
  text: string
  muted: string
  grid: string
  surface: string
  font: string
  dark: boolean
  cat: string[] // categorical slots, fixed order (never cycled)
  other: string // "unknown / other" bucket: neutral grey, never a hue
  seq: string[] // sequential ramp, near-zero first
}

// Validated categorical palette (dataviz reference): the first three slots pass every check in
// both modes, all pairs. Light-mode orange/aqua sit under 3:1 on white, so charts using them
// print their values on the marks and keep a table view.
export const CAT = {
  light: ['#257de0', '#f47230', '#00b894'],
  dark: ['#338ced', '#e76624', '#00a888'],
}
export const OTHER = { light: '#c2c2c2', dark: '#5a5a5a' }
// Sequential blue: light runs pale → deep; dark runs from near the surface → pale, so 0 recedes.
export const SEQ = {
  light: ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'],
  dark: ['#0e3d7e', '#1757ac', '#2370cd', '#257de0', '#519ced', '#84b9f3', '#b6d5f8'],
}

export function themeColors(dark: boolean) {
  const mode = dark ? 'dark' : 'light'
  return { cat: CAT[mode], other: OTHER[mode], seq: SEQ[mode] }
}

/** Colour for t in [0, 1] on a ramp (stepped, not blended: each step is a validated swatch). */
export function rampColor(ramp: string[], t: number) {
  return ramp[Math.min(ramp.length - 1, Math.max(0, Math.round(t * (ramp.length - 1))))]
}

/** Readable label ink on a filled swatch. */
export function inkOn(hex: string) {
  const n = parseInt(hex.slice(1), 16)
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => {
    const c = v / 255
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  })
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.3 ? '#0b0b0b' : '#ffffff'
}

/** A colour at some opacity, for canvas (which does not understand color-mix). */
export function alpha(color: string, a: number) {
  const hex = color.trim().replace('#', '')
  if (/^[0-9a-f]{3}$/i.test(hex) || /^[0-9a-f]{6}$/i.test(hex)) {
    const full = hex.length === 3 ? [...hex].map((ch) => ch + ch).join('') : hex
    const n = parseInt(full, 16)
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`
  }
  const m = color.match(/rgba?\(([^)]+)\)/)
  if (m) {
    const [r, g, b] = m[1].split(/[ ,/]+/)
    return `rgba(${r}, ${g}, ${b}, ${a})`
  }
  return color
}

/**
 * Server-only paletted PNG codec (node zlib).
 *
 * Masks are stored as 8-bit indexed PNGs whose palette index equals the class
 * id — the same layout Pillow writes and PaddleSeg's pseudo_color_prediction
 * produces. sharp cannot write a fixed palette (its `palette: true` quantizes
 * adaptively and would scramble ids), so the file is assembled directly.
 *
 * `decodePng` covers the masks we accept on import: bit depths 1/2/4/8,
 * color types 0 (gray), 2 (RGB), 3 (palette), 4 (gray+alpha), 6 (RGBA),
 * all five scanline filters, non-interlaced only.
 */
import { deflateSync, inflateSync } from 'zlib'
import { segPalette, IGNORE_INDEX } from './segmentation-annotations'
import type { RGB } from './seg-colors'

const CRC_TABLE = (() => {
  const t = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1)
    t[n] = c >>> 0
  }
  return t
})()

function crc32(buf: Buffer): number {
  let c = 0xFFFFFFFF
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xFF] ^ (c >>> 8)
  return (c ^ 0xFFFFFFFF) >>> 0
}

function pngChunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4)
  len.writeUInt32BE(data.length, 0)
  const typeBuf = Buffer.from(type, 'ascii')
  const crcBuf = Buffer.alloc(4)
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0)
  return Buffer.concat([len, typeBuf, data, crcBuf])
}

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])

/**
 * Encode an 8-bit paletted PNG. `indexed[y*width + x]` is the palette index
 * (== class id); `palette` supplies RGB triples (up to 256 entries).
 */
export function encodePalettedPng(width: number, height: number, indexed: Uint8Array, palette: RGB[]): Buffer {
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(width, 0)
  ihdr.writeUInt32BE(height, 4)
  ihdr[8] = 8   // bit depth
  ihdr[9] = 3   // color type: indexed
  ihdr[10] = 0  // compression: deflate
  ihdr[11] = 0  // filter: adaptive (we emit type 0 = None per row)
  ihdr[12] = 0  // interlace: none

  const paletteSize = Math.min(256, palette.length)
  const plte = Buffer.alloc(paletteSize * 3)
  for (let i = 0; i < paletteSize; i++) {
    plte[i * 3] = palette[i][0] & 0xFF
    plte[i * 3 + 1] = palette[i][1] & 0xFF
    plte[i * 3 + 2] = palette[i][2] & 0xFF
  }

  // Scanlines: each row prefixed with filter-type byte 0 (None).
  const raw = Buffer.alloc(height * (width + 1))
  for (let y = 0; y < height; y++) {
    raw[y * (width + 1)] = 0
    raw.set(indexed.subarray(y * width, (y + 1) * width), y * (width + 1) + 1)
  }
  return Buffer.concat([
    PNG_SIGNATURE,
    pngChunk('IHDR', ihdr),
    pngChunk('PLTE', plte),
    pngChunk('IDAT', deflateSync(raw, { level: 9 })),
    pngChunk('IEND', Buffer.alloc(0)),
  ])
}

export type DecodedPng =
  | { width: number; height: number; kind: 'indexed'; data: Uint8Array }
  | { width: number; height: number; kind: 'rgb'; data: Uint8Array }

const SAMPLES_PER_PIXEL: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }

/**
 * Decode a non-interlaced PNG. Grayscale and palette images return `indexed`
 * (the stored value — palette index or gray level — which for label maps is
 * the class id). RGB/RGBA/gray-alpha images return `rgb` triples (alpha
 * dropped) for palette snapping.
 */
export function decodePng(buf: Buffer): DecodedPng {
  if (buf.length < 8 || !buf.subarray(0, 8).equals(PNG_SIGNATURE)) throw new Error('Not a PNG file')
  let pos = 8
  let width = 0, height = 0, bitDepth = 0, colorType = 0
  const idat: Buffer[] = []
  while (pos + 8 <= buf.length) {
    const length = buf.readUInt32BE(pos)
    const type = buf.toString('ascii', pos + 4, pos + 8)
    const data = buf.subarray(pos + 8, pos + 8 + length)
    if (data.length !== length) throw new Error(`Truncated PNG chunk ${type}`)
    if (type === 'IHDR') {
      width = data.readUInt32BE(0); height = data.readUInt32BE(4)
      bitDepth = data[8]; colorType = data[9]
      if (data[12] !== 0) throw new Error('Interlaced PNGs are not supported; re-save without interlacing')
    } else if (type === 'IDAT') {
      idat.push(data)
    } else if (type === 'IEND') {
      break
    }
    pos += 12 + length
  }
  if (!width || !height) throw new Error('PNG is missing IHDR')
  if (!idat.length) throw new Error('PNG has no image data')
  const samples = SAMPLES_PER_PIXEL[colorType]
  if (samples === undefined) throw new Error(`Unsupported PNG color type ${colorType}`)
  if (![1, 2, 4, 8].includes(bitDepth)) throw new Error(`Unsupported PNG bit depth ${bitDepth}`)
  if (colorType !== 0 && colorType !== 3 && bitDepth !== 8) {
    throw new Error(`Unsupported PNG: color type ${colorType} at bit depth ${bitDepth} (only 8-bit RGB/RGBA)`)
  }

  const raw = inflateSync(Buffer.concat(idat))
  const rowBits = width * samples * bitDepth
  const rowBytes = Math.ceil(rowBits / 8)
  const stride = rowBytes + 1
  const expected = height * stride
  if (raw.length < expected) throw new Error(`Truncated PNG image data (${raw.length} < ${expected})`)

  // Undo scanline filters. `bpp` is bytes per complete pixel for Sub/Average/
  // Paeth (at sub-byte depths it is 1).
  const bpp = Math.max(1, (samples * bitDepth) / 8)
  const out = Buffer.alloc(height * rowBytes)
  const paeth = (a: number, b: number, c: number) => {
    const p = a + b - c
    const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c)
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c
  }
  for (let y = 0; y < height; y++) {
    const filter = raw[y * stride]
    const src = y * stride + 1, dst = y * rowBytes
    const prev = (y - 1) * rowBytes
    for (let x = 0; x < rowBytes; x++) {
      const v = raw[src + x]
      const a = x >= bpp ? out[dst + x - bpp] : 0
      const b = y > 0 ? out[prev + x] : 0
      const c = x >= bpp && y > 0 ? out[prev + x - bpp] : 0
      out[dst + x] = filter === 0 ? v
        : filter === 1 ? (v + a) & 0xFF
        : filter === 2 ? (v + b) & 0xFF
        : filter === 3 ? (v + ((a + b) >> 1)) & 0xFF
        : filter === 4 ? (v + paeth(a, b, c)) & 0xFF
        : (() => { throw new Error(`Unsupported PNG filter ${filter}`) })()
    }
  }

  // Expand to one byte per pixel (sub-byte depths unpack MSB-first).
  const pixels = new Uint8Array(width * height * samples)
  if (bitDepth === 8) {
    for (let y = 0; y < height; y++) {
      pixels.set(out.subarray(y * rowBytes, y * rowBytes + width * samples), y * width * samples)
    }
  } else {
    const mask = (1 << bitDepth) - 1
    const scale = 255 / mask
    let p = 0
    for (let y = 0; y < height; y++) {
      const row = out.subarray(y * rowBytes, (y + 1) * rowBytes)
      for (let i = 0; i < width * samples; i++) {
        const shift = 8 - bitDepth - (i * bitDepth) % 8
        pixels[p++] = ((row[(i * bitDepth) >> 3] >> shift) & mask) * scale
      }
    }
  }

  if (colorType === 0 || colorType === 3) return { width, height, kind: 'indexed', data: pixels }
  // RGB / RGBA / gray+alpha -> RGB triples for palette snapping.
  const rgb = new Uint8Array(width * height * 3)
  if (colorType === 2) {
    rgb.set(pixels)
  } else if (colorType === 6) {
    for (let i = 0, j = 0; i < pixels.length; i += 4, j += 3) {
      rgb[j] = pixels[i]; rgb[j + 1] = pixels[i + 1]; rgb[j + 2] = pixels[i + 2]
    }
  } else {
    for (let i = 0, j = 0; i < pixels.length; i += 2, j += 3) {
      rgb[j] = rgb[j + 1] = rgb[j + 2] = pixels[i]
    }
  }
  return { width, height, kind: 'rgb', data: rgb }
}

/** How far an RGB pixel may sit from a palette color (napari RGB_SNAP_TOL/MAX_OFF). */
const RGB_SNAP_TOL = 30
const RGB_SNAP_MAX_OFF = 0.05

/**
 * Interpret an uploaded mask like annotate.py `read_external_mask`:
 * indexed masks are taken at face value; RGB pixels snap to the nearest of
 * the valid palette ids (0..numClasses-1 and 255) and the file is rejected
 * when more than 5% of pixels are off-palette — that is what a blended
 * `added_prediction/` preview looks like. Unknown ids are an error.
 */
export function masksFromDecoded(decoded: DecodedPng, numClasses: number): { labels: Uint8Array; note: string } {
  let labels: Uint8Array
  let note: string
  if (decoded.kind === 'indexed') {
    labels = decoded.data
    note = 'indexed'
  } else {
    const palette = segPalette(numClasses)
    const valid = [...Array(numClasses).keys(), IGNORE_INDEX]
    labels = new Uint8Array(decoded.width * decoded.height)
    let off = 0
    for (let i = 0, j = 0; i < labels.length; i++, j += 3) {
      const r = decoded.data[j], g = decoded.data[j + 1], b = decoded.data[j + 2]
      let best = Infinity, bestId = 0
      for (const id of valid) {
        const dr = r - palette[id][0], dg = g - palette[id][1], db = b - palette[id][2]
        const d = dr * dr + dg * dg + db * db
        if (d < best) { best = d; bestId = id }
      }
      labels[i] = bestId
      if (best > RGB_SNAP_TOL * RGB_SNAP_TOL) off++
    }
    const share = off / labels.length
    if (share > RGB_SNAP_MAX_OFF) {
      throw new Error(`${Math.round(share * 100)}% of pixels are not PaddleSeg palette colors — this looks like a blended preview (added_prediction/), not a label map; use pseudo_color_prediction/ instead`)
    }
    note = `RGB snapped to palette (${(share * 100).toFixed(2)}% off-palette)`
  }
  const unknown = new Set<number>()
  for (let i = 0; i < labels.length; i++) {
    const v = labels[i]
    if (v !== IGNORE_INDEX && v >= numClasses) unknown.add(v)
  }
  if (unknown.size) {
    throw new Error(`class ids ${[...unknown].sort((a, b) => a - b).join(', ')} are outside 0..${numClasses - 1} (num_classes=${numClasses})`)
  }
  return { labels, note }
}

/** PNG buffer -> label indices (see masksFromDecoded). */
export function masksFromPng(buf: Buffer, numClasses: number): { labels: Uint8Array; width: number; height: number; note: string } {
  const decoded = decodePng(buf)
  const { labels, note } = masksFromDecoded(decoded, numClasses)
  return { labels, width: decoded.width, height: decoded.height, note }
}

'use client'

import { useMemo, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog'
import { toast } from '@/hooks/use-toast'
import { ArrowDown, ArrowUp, Download, Plus, Trash2 } from 'lucide-react'

export type TemplateRow = { name: string; from: number | null }
export type TemplateSection = {
  key: string
  title: string
  items: string[]
  /** Hint shown beside each row, e.g. "12 instances" — drives delete warnings. */
  usage?: (name: string) => string
  /** First row is locked (name readonly, cannot move/delete). */
  fixedFirst?: boolean
  min?: number
}

type Row = { id: number; name: string; from: number | null }
type Draft = Record<string, Row[]>

const nameIssue = (value: string) =>
  !value.trim() ? 'Name is required' :
  value.trim().length > 100 ? 'Name must be at most 100 characters' :
  /[\r\n]/.test(value.trim()) ? 'Name must be one line' : null

/** Merge an imported name list into the draft rows, keeping existing rows. */
function mergeNames(rows: Row[], imported: string[], fixedFirst: boolean, nextId: () => number): { rows: Row[]; added: number } {
  let list = imported.map(v => v.trim()).filter(Boolean)
  if (fixedFirst) list = list.filter(v => v !== rows[0]?.name)
  const order = new Map(list.map((v, i) => [v, i]))
  const movable = rows.slice(fixedFirst ? 1 : 0)
  const inFile = movable.filter(r => order.has(r.name))
  const rest = movable.filter(r => !order.has(r.name))
  inFile.sort((a, b) => order.get(a.name)! - order.get(b.name)!)
  const seen = new Set(inFile.map(r => r.name))
  const appended = list.filter(v => !seen.has(v)).map(v => ({ id: nextId(), name: v, from: null }))
  return { rows: [...rows.slice(0, fixedFirst ? 1 : 0), ...inFile, ...rest, ...appended], added: appended.length }
}

/**
 * Structured "names template" editor shared by the localization and
 * segmentation annotators. Rows track their original index (`from`) so the
 * caller can tell renames/reorders from additions and deletions — never
 * throws: invalid names disable Apply and deleted names that are still in
 * use surface as a warning instead.
 */
export function TemplateEditor({
  sections, open, onOpenChange, onApply, description, exportName = 'template', footer,
}: {
  sections: TemplateSection[]
  open: boolean
  onOpenChange: (open: boolean) => void
  onApply: (result: Record<string, TemplateRow[]>) => void
  description?: string
  exportName?: string
  /** Extra controls rendered above the Apply button (e.g. deletion handling). */
  footer?: React.ReactNode
}) {
  const counter = useRef(0)
  const nextId = () => ++counter.current
  const seed = (): Draft => Object.fromEntries(sections.map(s => [s.key, s.items.map((name, from) => ({ id: nextId(), name, from }))]))
  const [draft, setDraft] = useState<Draft>(seed)
  const [removed, setRemoved] = useState<Record<string, Row[]>>({})
  const lastOpen = useRef(false)
  if (open !== lastOpen.current) {
    lastOpen.current = open
    if (open) { setDraft(seed()); setRemoved({}) }
  }

  const issues = useMemo(() => {
    const out: Record<string, (string | null)[]> = {}
    for (const s of sections) {
      const rows = draft[s.key] ?? []
      const seen = new Map<string, number>()
      out[s.key] = rows.map(row => {
        const issue = nameIssue(row.name)
        if (issue) return issue
        const name = row.name.trim()
        if (seen.has(name)) return 'Duplicate name'
        seen.set(name, 1)
        return null
      })
    }
    return out
  }, [draft, sections])
  const invalid = sections.some(s => {
    const rows = draft[s.key] ?? []
    return (s.min ?? 0) > rows.length || (issues[s.key] ?? []).some(Boolean)
  })

  const update = (key: string, rows: Row[]) => setDraft(d => ({ ...d, [key]: rows }))
  const move = (key: string, i: number, dir: -1 | 1) => {
    const rows = [...draft[key]]
    const j = i + dir
    if (j < 0 || j >= rows.length) return
    ;[rows[i], rows[j]] = [rows[j], rows[i]]
    update(key, rows)
  }
  const del = (key: string, i: number) => {
    const rows = [...draft[key]]
    const [row] = rows.splice(i, 1)
    update(key, rows)
    if (row.from !== null) setRemoved(r => ({ ...r, [key]: [...(r[key] ?? []), row] }))
  }

  async function importFile(file: File, key: string) {
    try {
      const text = (await file.text()).replace(/^﻿/, '')
      const fixedFirst = sections.find(s => s.key === key)?.fixedFirst
      if (/\.txt$/i.test(file.name)) {
        const names = text.split(/\r?\n/)
        const { rows, added } = mergeNames(draft[key], names, !!fixedFirst, nextId)
        update(key, rows)
        toast({ title: 'Template imported', description: added ? `${added} name(s) added; existing names kept their annotations.` : 'Order applied; nothing new.' })
        return
      }
      const raw = JSON.parse(text)
      // autotrain-template, localization project or segmentation project JSON.
      const lists: Record<string, string[]> = {}
      if (Array.isArray(raw?.classes)) lists.classes = raw.classes
      if (Array.isArray(raw?.labels)) lists.labels = raw.labels
      if (Array.isArray(raw?.keypointNames)) lists.keypointNames = raw.keypointNames
      let added = 0, matched = 0
      const next = { ...draft }
      for (const s of sections) {
        const names = lists[s.key]
        if (!names?.length) continue
        const merged = mergeNames(next[s.key], names.map(String), !!s.fixedFirst, nextId)
        next[s.key] = merged.rows
        added += merged.added
        matched++
      }
      if (!matched) throw new Error('The file does not contain a class/label/keypoint template')
      setDraft(next)
      toast({ title: 'Template imported', description: added ? `${added} name(s) added; existing names kept their annotations.` : 'Order applied; nothing new.' })
    } catch (error) {
      toast({ title: 'Import failed', description: error instanceof Error ? error.message : String(error), variant: 'destructive' })
    }
  }

  function exportTemplate() {
    const data: Record<string, unknown> = { format: 'autotrain-template', version: 1 }
    for (const s of sections) data[s.key] = (draft[s.key] ?? []).map(r => r.name.trim())
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `${exportName}.json`
    anchor.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  function apply() {
    const result: Record<string, TemplateRow[]> = {}
    for (const s of sections) result[s.key] = (draft[s.key] ?? []).map(r => ({ name: r.name.trim(), from: r.from }))
    onApply(result)
    onOpenChange(false)
  }

  return <Dialog open={open} onOpenChange={onOpenChange}>
    <DialogContent className="sm:max-w-2xl max-h-[90vh] overflow-y-auto">
      <DialogHeader>
        <DialogTitle>Classes &amp; template</DialogTitle>
        <DialogDescription>{description ?? 'Rename, reorder, add or remove entries. Renames and reorders keep existing annotations; deleting an entry that is still in use removes its annotations.'}</DialogDescription>
      </DialogHeader>
      <div className="space-y-5">
        {sections.map(section => {
          const rows = draft[section.key] ?? []
          const gone = removed[section.key] ?? []
          const locked = (i: number) => !!section.fixedFirst && i === 0
          return <div key={section.key} className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-medium">{section.title}</h3>
              <div className="flex gap-2">
                <label className="cursor-pointer text-xs underline">Import
                  <input type="file" accept=".json,.txt" className="hidden" onChange={e => {
                    const file = e.target.files?.[0]
                    e.target.value = ''
                    if (file) void importFile(file, section.key)
                  }} />
                </label>
                <button className="text-xs underline" onClick={() => update(section.key, [...rows, { id: nextId(), name: '', from: null }])}>
                  <Plus className="mr-0.5 inline size-3" />Add
                </button>
              </div>
            </div>
            <div className="space-y-1">
              {rows.map((row, i) => <div key={row.id} className="flex items-center gap-1">
                <Input className="h-8 flex-1" value={row.name} readOnly={locked(i)} disabled={locked(i)} maxLength={120}
                  onChange={e => update(section.key, rows.map((r, j) => j === i ? { ...r, name: e.target.value } : r))} />
                <span className="w-28 truncate text-right text-xs text-muted-foreground" title={row.from !== null && section.usage ? section.usage(section.items[row.from]) : ''}>
                  {row.from !== null && section.usage ? section.usage(section.items[row.from]) : row.from === null ? 'new' : ''}
                </span>
                <Button size="icon" variant="ghost" className="size-8" aria-label="Move up" disabled={i === 0 || locked(i) || locked(i - 1)} onClick={() => move(section.key, i, -1)}><ArrowUp className="size-3.5" /></Button>
                <Button size="icon" variant="ghost" className="size-8" aria-label="Move down" disabled={i === rows.length - 1 || locked(i) || locked(i + 1)} onClick={() => move(section.key, i, 1)}><ArrowDown className="size-3.5" /></Button>
                <Button size="icon" variant="ghost" className="size-8 text-destructive" aria-label="Delete" disabled={locked(i)} onClick={() => del(section.key, i)}><Trash2 className="size-3.5" /></Button>
                {issues[section.key]?.[i] && <span className="text-xs text-destructive">{issues[section.key][i]}</span>}
              </div>)}
              {(section.min ?? 0) > rows.length && <p className="text-xs text-destructive">{section.title} needs at least {section.min} entr{section.min === 1 ? 'y' : 'ies'}.</p>}
              {gone.length > 0 && <div className="rounded bg-amber-50 p-2 text-xs text-amber-800 dark:bg-amber-950 dark:text-amber-200">
                {gone.map(row => {
                  const usage = row.from !== null ? section.usage?.(section.items[row.from]) : undefined
                  return <p key={row.id}>{row.name} will be removed{usage ? ` (${usage})` : ''}.</p>
                })}
              </div>}
            </div>
          </div>
        })}
        {footer}
        <div className="flex items-center justify-between gap-2">
          <Button variant="outline" size="sm" onClick={exportTemplate}><Download className="mr-1 size-4" />Export template</Button>
          <Button disabled={invalid} onClick={apply}>Apply template</Button>
        </div>
      </div>
    </DialogContent>
  </Dialog>
}

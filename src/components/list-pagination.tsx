'use client'

import {
  Pagination,
  PaginationContent,
  PaginationItem,
  PaginationLink,
  PaginationNext,
  PaginationPrevious,
} from '@/components/ui/pagination'

/**
 * Numbered pagination shared by the server-paged list pages. Renders nothing
 * when a single page covers the whole result set.
 */
export function ListPagination({
  page,
  pageCount,
  onPageChange,
}: {
  page: number
  pageCount: number
  onPageChange: (p: number) => void
}) {
  if (pageCount <= 1) return null
  return (
    <Pagination>
      <PaginationContent>
        <PaginationItem>
          <PaginationPrevious
            aria-disabled={page <= 1}
            className={page <= 1 ? 'pointer-events-none opacity-50' : 'cursor-pointer'}
            onClick={(e) => { e.preventDefault(); if (page > 1) onPageChange(page - 1) }}
          />
        </PaginationItem>
        {Array.from({ length: pageCount }, (_, i) => i + 1)
          .filter((n) => n === 1 || n === pageCount || Math.abs(n - page) <= 1 || (page <= 3 && n <= 4) || (page >= pageCount - 2 && n >= pageCount - 3))
          .reduce<(number | 'ellipsis')[]>((acc, n) => {
            const prev = acc[acc.length - 1]
            if (typeof prev === 'number' && n - prev > 1) acc.push('ellipsis')
            acc.push(n)
            return acc
          }, [])
          .map((item, i) => (
            <PaginationItem key={`${item}-${i}`}>
              {item === 'ellipsis' ? (
                <PaginationLink className="pointer-events-none">…</PaginationLink>
              ) : (
                <PaginationLink
                  href="#"
                  isActive={item === page}
                  onClick={(e) => { e.preventDefault(); onPageChange(item) }}
                >
                  {item}
                </PaginationLink>
              )}
            </PaginationItem>
          ))}
        <PaginationItem>
          <PaginationNext
            aria-disabled={page >= pageCount}
            className={page >= pageCount ? 'pointer-events-none opacity-50' : 'cursor-pointer'}
            onClick={(e) => { e.preventDefault(); if (page < pageCount) onPageChange(page + 1) }}
          />
        </PaginationItem>
      </PaginationContent>
    </Pagination>
  )
}

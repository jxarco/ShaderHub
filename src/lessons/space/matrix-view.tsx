import { cn } from '@/lib/utils';
import { show } from '../book/plane';

/** A table of numbers between brackets. Each column can have its color, which says what it does. */
export function MatrixView({ rows, label, colors, digits = 2, className }: { rows: number[][]; label: string; colors?: (string | undefined)[]; digits?: number; className?: string }) {
    return (
        <div role="img" aria-label={`${label}: ${rows.map((row) => row.map((value) => show(value, digits)).join(', ')).join('; ')}`} className={cn('relative inline-block px-2.5 py-1', className)}>
            <span aria-hidden className="absolute inset-y-0 left-0 w-1.5 rounded-l-[3px] border-y-[1.5px] border-l-[1.5px] border-foreground" />
            <span aria-hidden className="absolute inset-y-0 right-0 w-1.5 rounded-r-[3px] border-y-[1.5px] border-r-[1.5px] border-foreground" />
            <div aria-hidden className="grid gap-x-3 gap-y-0.5 font-mono text-sm tabular-nums" style={{ gridTemplateColumns: `repeat(${rows[0].length}, minmax(${digits + 3}ch, auto))` }}>
                {rows.flatMap((row, i) =>
                    row.map((value, j) => (
                        <span key={`${i}${j}`} className="text-right" style={{ color: colors?.[j] }}>
                            {show(value, digits)}
                        </span>
                    ))
                )}
            </div>
        </div>
    );
}

import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';

/** Marks something that has its place, but does not work yet. */
export function Soon({ className, children }: { className?: string; children?: ReactNode }) {
    return (
        <span className={cn('shrink-0 rounded-md border px-1.5 py-0.5 text-xs font-normal tracking-normal text-muted-foreground', className)}>
            {children}
            Soon
        </span>
    );
}

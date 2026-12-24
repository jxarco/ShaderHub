import type { ReactNode } from 'react';
import { Link } from 'react-router';
import { profilePath } from '@/data/profiles';
import { cn } from '@/lib/utils';

/** Leads to the page of someone, or is only text when they do not have a public one. */
export function AuthorLink({ handle, className, children }: { handle: string | null; className?: string; children: ReactNode }) {
    if (!handle) return <span className={className}>{children}</span>;
    return (
        <Link to={profilePath(handle)} className={cn('rounded-sm underline-offset-4 outline-none hover:text-foreground hover:underline focus-visible:ring-3 focus-visible:ring-ring/50', className)}>
            {children}
        </Link>
    );
}

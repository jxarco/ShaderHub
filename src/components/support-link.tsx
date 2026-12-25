import { Coffee } from 'lucide-react';
import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';

/** A quiet link to the Ko-fi page that helps to pay for ShaderHub. */
export function SupportLink({ children, className }: { children: ReactNode; className?: string }) {
    return (
        <a
            href="https://ko-fi.com/jxarco"
            target="_blank"
            rel="noopener noreferrer"
            className={cn('inline-flex items-center gap-2 rounded-md text-sm text-muted-foreground outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50', className)}
        >
            <Coffee aria-hidden className="size-4 shrink-0" />
            <span className="underline underline-offset-4">{children}</span>
        </a>
    );
}

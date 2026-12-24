import { AuthorLink } from '@/components/author-link';
import { listProfiles } from '@/data/community';
import { readRichText } from '@/format/rich-text';
import { useRequest } from '@/hooks/use-request';
import { cn } from '@/lib/utils';

/** What someone wrote about a shader. Mentions lead to the people who have a public page. */
export function RichText({ source, className }: { source: string; className?: string }) {
    const { data: profiles } = useRequest(listProfiles);
    return (
        <p className={cn('break-words whitespace-pre-line', className)}>
            {readRichText(source).map((span, i) => {
                const style = cn(span.bold && 'font-semibold', span.italic && 'italic', span.underline && 'underline underline-offset-4') || undefined;
                if (span.kind === 'link') {
                    return (
                        <a key={i} href={span.href} target="_blank" rel="noopener noreferrer nofollow" className={cn(style, 'rounded-sm underline underline-offset-4 outline-none hover:no-underline focus-visible:ring-3 focus-visible:ring-ring/50')}>
                            {span.text}
                        </a>
                    );
                }
                if (span.kind === 'mention') {
                    const known = profiles?.some(({ handle, isPublic }) => isPublic && handle === span.handle);
                    return (
                        <AuthorLink key={i} handle={known ? span.handle : null} className={cn(style, known && 'font-medium')}>
                            {span.text}
                        </AuthorLink>
                    );
                }
                return (
                    <span key={i} className={style}>
                        {span.text}
                    </span>
                );
            })}
        </p>
    );
}

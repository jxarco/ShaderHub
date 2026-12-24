import { Trash2 } from 'lucide-react';
import type { ReactNode } from 'react';
import { toast } from 'sonner';
import { HighlightedCode } from '@/components/highlighted-code';
import { IconButton } from '@/components/icon-button';
import { deleteSnippet, restoreSnippet, type LocalSnippet } from './local-snippets';

/** One that someone saved. Its code is its picture. */
export function LocalSnippetCard({ snippet, children }: { snippet: LocalSnippet; children: ReactNode }) {
    const remove = () => {
        deleteSnippet(snippet.id);
        toast(`${snippet.name} deleted`, { action: { label: 'Undo', onClick: () => restoreSnippet(snippet) } });
    };
    return (
        <li className="min-w-0 overflow-hidden rounded-xl border">
            <div className="flex items-center gap-1 border-b py-1 pr-1 pl-3">
                <h4 className="min-w-0 flex-1 truncate text-sm font-medium">{snippet.name}</h4>
                {children}
                <IconButton label={`Delete ${snippet.name}`} size="icon-sm" onClick={remove}>
                    <Trash2 />
                </IconButton>
            </div>
            <HighlightedCode code={snippet.code} language={snippet.language} className="max-h-36 px-3 py-2.5 text-xs" />
        </li>
    );
}

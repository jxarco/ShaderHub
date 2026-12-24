import { useState } from 'react';
import { toast } from 'sonner';
import { HighlightedCode } from '@/components/highlighted-code';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import type { Language } from '@/format/project';
import { definitionsOf, saveSnippet } from './local-snippets';

interface Props {
    /** What to save, or null while there is nothing. */
    draft: { code: string; extra: string[] } | null;
    language: Language;
    onClose: () => void;
}

export function SaveSnippetDialog({ draft, language, onClose }: Props) {
    return (
        <Dialog open={Boolean(draft)} onOpenChange={(open) => !open && onClose()}>
            {draft && (
                <DialogContent className="sm:max-w-lg">
                    <SaveSnippet draft={draft} language={language} onClose={onClose} />
                </DialogContent>
            )}
        </Dialog>
    );
}

function SaveSnippet({ draft: { code, extra }, language, onClose }: Props & { draft: NonNullable<Props['draft']> }) {
    // The last function is usually the one that uses the others
    const [name, setName] = useState(() => definitionsOf({ code, language }).at(-1)?.name ?? '');
    const save = () => {
        if (!saveSnippet({ name: name.trim(), language, code })) {
            toast.error('This browser is not letting ShaderHub save anything', { description: 'Allow site data, or free some space, and try again.' });
            return;
        }
        toast(`${name.trim()} saved`, { description: 'It is with your snippets, on this device.' });
        onClose();
    };
    return (
        <form
            className="grid min-w-0 gap-4"
            onSubmit={(event) => {
                event.preventDefault();
                if (name.trim()) save();
            }}
        >
            <DialogHeader>
                <DialogTitle>Save as a snippet</DialogTitle>
                <DialogDescription>It stays in this browser, ready for any shader in {language.toUpperCase()}.</DialogDescription>
            </DialogHeader>
            <div className="grid gap-2">
                <Label htmlFor="snippet-name">Name</Label>
                <Input id="snippet-name" value={name} maxLength={64} autoFocus onChange={(event) => setName(event.target.value)} />
            </div>
            <div className="min-w-0 overflow-hidden rounded-xl border">
                <HighlightedCode code={code} language={language} className="max-h-64 px-3 py-2.5 text-xs" />
            </div>
            {extra.length > 0 && (
                <p className="text-muted-foreground">
                    It needs {extra.join(', ')}, so {extra.length > 1 ? 'they go' : 'it goes'} along.
                </p>
            )}
            <DialogFooter>
                <Button type="button" variant="outline" onClick={onClose}>
                    Cancel
                </Button>
                <Button type="submit" disabled={!name.trim()}>
                    Save
                </Button>
            </DialogFooter>
        </form>
    );
}

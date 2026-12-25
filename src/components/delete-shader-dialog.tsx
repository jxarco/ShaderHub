import { useState } from 'react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { accountProblem } from '@/data/account';
import type { CommunityShader } from '@/data/community';
import { deleteShader } from '@/data/own-shaders';

/** Asks before deleting something that cannot come back. It is open while there is a shader. */
export function DeleteShaderDialog({ shader, onDeleted, onClose }: { shader: CommunityShader | null; onDeleted: (shader: CommunityShader) => void; onClose: () => void }) {
    const [busy, setBusy] = useState(false);
    const remove = async () => {
        if (busy || !shader) return;
        setBusy(true);
        try {
            await deleteShader(shader);
            toast(`${shader.name} deleted`);
            onDeleted(shader);
            onClose();
        } catch (error) {
            toast.error('It could not be deleted', { description: accountProblem(error, 'save') });
        }
        setBusy(false);
    };
    return (
        <Dialog open={shader !== null} onOpenChange={(open) => !open && onClose()}>
            <DialogContent>
                <DialogHeader>
                    <DialogTitle>Delete {shader?.name}?</DialogTitle>
                    <DialogDescription>It is deleted for good, with its likes and comments. This cannot be undone.</DialogDescription>
                </DialogHeader>
                <DialogFooter>
                    <Button variant="outline" size="lg" onClick={onClose}>
                        Keep it
                    </Button>
                    <Button variant="destructive" size="lg" aria-disabled={busy} onClick={() => void remove()}>
                        {busy ? 'Deleting it' : 'Delete it'}
                    </Button>
                </DialogFooter>
            </DialogContent>
        </Dialog>
    );
}

import { Globe, Lock } from 'lucide-react';
import { useState } from 'react';
import { Choice } from '@/components/choice';
import { Field, Form } from '@/components/form';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { accountProblem } from '@/data/account';
import { COLLECTION_NAME_LENGTH } from '@/data/collection-limits';
import type { CollectionDetails } from '@/data/collections';

const VISIBILITY = [
    { value: false, label: 'Private', Icon: Lock },
    { value: true, label: 'Public', Icon: Globe }
] as const;

interface Props {
    title: string;
    submit: string;
    /** What it starts with. The dialog is open while there is something. */
    details: CollectionDetails | null;
    /** Closes when it ends well. */
    onSubmit: (details: CollectionDetails) => Promise<void>;
    onClose: () => void;
}

/** The name of a collection, and who can see it. */
export function CollectionDialog({ title, submit, details, onSubmit, onClose }: Props) {
    return (
        <Dialog open={details !== null} onOpenChange={(open) => !open && onClose()}>
            <DialogContent className="gap-5 p-5">
                <DialogHeader>
                    <DialogTitle>{title}</DialogTitle>
                    <DialogDescription>A list of shaders, yours or from others, to find them together.</DialogDescription>
                </DialogHeader>
                {details && <CollectionForm details={details} submit={submit} onSubmit={onSubmit} onClose={onClose} />}
            </DialogContent>
        </Dialog>
    );
}

function CollectionForm({ details, submit, onSubmit, onClose }: Omit<Props, 'title' | 'details'> & { details: CollectionDetails }) {
    const [isPublic, setPublic] = useState(details.isPublic);
    return (
        <Form
            submit={submit}
            working="Saving it"
            explain={(error) => accountProblem(error, 'save')}
            onSubmit={async (value) => {
                await onSubmit({ name: value('name').trim(), isPublic });
                onClose();
            }}
        >
            <Field label="Name" name="name" defaultValue={details.name} maxLength={COLLECTION_NAME_LENGTH} required autoFocus autoComplete="off" />
            <Choice title="Who can see it" value={isPublic} options={VISIBILITY} onChange={setPublic} note={isPublic ? 'Anyone with its address, or from your profile. Private shaders in it are still only yours.' : 'Only you.'} />
        </Form>
    );
}

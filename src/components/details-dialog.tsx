import { Globe, Lock } from 'lucide-react';
import { useId, useState, type ReactNode } from 'react';
import { Choice } from '@/components/choice';
import { Field, Form } from '@/components/form';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Label } from '@/components/ui/label';
import { Textarea } from '@/components/ui/textarea';
import { accountProblem } from '@/data/account';
import { MAX_TAGS, readTags, type Details } from '@/data/details';
import { describe } from '@/data/own-shaders';
import { editableText } from '@/format/rich-text';

interface Props {
    title: string;
    text: string;
    submit: string;
    working: string;
    /** What it starts with. The dialog is open while there is something. */
    details: Details | null;
    /** Something to know before saving. */
    children?: ReactNode;
    /** Closes when it ends well. */
    onSubmit: (details: Details) => Promise<void>;
    onClose: () => void;
}

const VISIBILITY = [
    { value: false, label: 'Private', Icon: Lock },
    { value: true, label: 'Public', Icon: Globe }
] as const;
const REMIXES = [
    { value: true, label: 'Yes' },
    { value: false, label: 'No' }
] as const;

/** What the author of a shader tells about it, and who can see it. */
export function DetailsDialog({ title, text, details, onClose, ...props }: Props) {
    return (
        <Dialog open={details !== null} onOpenChange={(open) => !open && onClose()}>
            <DialogContent className="max-h-[calc(100dvh-2rem)] gap-5 overflow-y-auto p-5">
                <DialogHeader>
                    <DialogTitle>{title}</DialogTitle>
                    <DialogDescription>{text}</DialogDescription>
                </DialogHeader>
                {details && <DetailsForm details={details} onClose={onClose} {...props} />}
            </DialogContent>
        </Dialog>
    );
}

function DetailsForm({ details, submit, working, children, onSubmit, onClose }: Omit<Props, 'title' | 'text' | 'details'> & { details: Details }) {
    const id = useId();
    const [description] = useState({ source: details.description, editable: editableText(details.description) });
    const [isPublic, setPublic] = useState(details.isPublic);
    const [remixable, setRemixable] = useState(details.remixable);
    return (
        <Form
            submit={submit}
            working={working}
            explain={(error) => accountProblem(error, 'save')}
            onSubmit={async (value) => {
                await onSubmit({ name: value('name').trim(), description: describe(value('description'), description), tags: readTags(value('tags')), isPublic, remixable });
                onClose();
            }}
        >
            <Field label="Name" name="name" defaultValue={details.name} maxLength={64} required autoFocus />
            <div className="grid gap-2">
                <Label htmlFor={id}>Description (optional)</Label>
                <Textarea id={id} name="description" defaultValue={description.editable} maxLength={500} aria-describedby={`${id}-hint`} />
                <p id={`${id}-hint`} className="text-xs text-muted-foreground">
                    It can have links, [links with a text](https://…), **bold**, *italic* and @names
                </p>
            </div>
            <Field label="Tags (optional)" name="tags" defaultValue={details.tags.join(', ')} hint={`Up to ${MAX_TAGS}, with commas between them`} />
            <Choice title="Who can see it" value={isPublic} options={VISIBILITY} onChange={setPublic} note={isPublic ? 'It appears in Explore and in your profile, with its code.' : 'Only you, from any device where you sign in.'} />
            {isPublic && <Choice title="Let others save their own version" value={remixable} options={REMIXES} onChange={setRemixable} note="It says that it comes from yours, with a link." />}
            {children}
        </Form>
    );
}

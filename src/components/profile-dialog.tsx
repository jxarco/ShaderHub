import { Globe, Lock } from 'lucide-react';
import { useCallback, useId, useState } from 'react';
import { toast } from 'sonner';
import { Choice } from '@/components/choice';
import { Field, Form } from '@/components/form';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Label } from '@/components/ui/label';
import { Textarea } from '@/components/ui/textarea';
import { UserAvatar } from '@/components/user-avatar';
import { accountProblem, changeProfile } from '@/data/account';
import { AccountError } from '@/data/account-error';
import { listCommunityShaders } from '@/data/community';
import { avatarAddress, BIO_LENGTH, NAME_LENGTH, readAvatar, type AvatarChoice, type Profile } from '@/data/profiles';
import { useRequest } from '@/hooks/use-request';
import { cn } from '@/lib/utils';

const VISIBILITY = [
    { value: true, label: 'Public', Icon: Globe },
    { value: false, label: 'Private', Icon: Lock }
] as const;

type Kind = 'keep' | 'none' | AvatarChoice['kind'];

/** What others see of whoever is signed in. */
export function ProfileDialog({ profile, open, onOpenChange, onSaved }: { profile: Profile; open: boolean; onOpenChange: (open: boolean) => void; onSaved: () => void }) {
    return (
        <Dialog open={open} onOpenChange={onOpenChange}>
            <DialogContent className="max-h-[calc(100dvh-2rem)] gap-5 overflow-y-auto p-5">
                <DialogHeader>
                    <DialogTitle>Edit your profile</DialogTitle>
                    <DialogDescription>Your username, @{profile.handle}, is part of the address of your page and cannot change.</DialogDescription>
                </DialogHeader>
                {/* Inside, so that it starts again every time it opens */}
                <ProfileForm
                    profile={profile}
                    onDone={() => {
                        onOpenChange(false);
                        onSaved();
                    }}
                />
            </DialogContent>
        </Dialog>
    );
}

function ProfileForm({ profile, onDone }: { profile: Profile; onDone: () => void }) {
    const id = useId();
    const [before] = useState(() => (profile.avatar ? readAvatar(profile.avatar) : null));
    /** A picture from the first version, which could come from anywhere. It can stay, but not be chosen again. */
    const other = profile.avatar !== null && !before;
    const [kind, setKind] = useState<Kind>(before?.kind ?? (other ? 'keep' : 'none'));
    const [shaderId, setShaderId] = useState(before?.kind === 'shader' ? before.shaderId : null);
    const [github, setGithub] = useState(before?.kind === 'github' ? before.name : '');
    const [isPublic, setPublic] = useState(profile.isPublic);

    const choice: AvatarChoice | null = kind === 'shader' && shaderId ? { kind, shaderId } : kind === 'github' ? { kind, name: github.trim() } : null;
    const kinds: { value: Kind; label: string }[] = [
        ...(other ? [{ value: 'keep' as const, label: 'Keep' }] : []),
        { value: 'none', label: 'Initials' },
        { value: 'shader', label: 'A shader' },
        { value: 'github', label: 'GitHub' }
    ];
    return (
        <Form
            submit="Save profile"
            working="Saving it"
            explain={(error) => accountProblem(error, 'save')}
            onSubmit={async (value) => {
                if (kind === 'shader' && !choice) throw new AccountError('Choose one of your shaders for your picture.');
                if (choice && !avatarAddress(choice)) throw new AccountError('Write your GitHub username, without the rest of the address.');
                await changeProfile({ name: value('name').trim(), bio: value('bio').trim(), isPublic, ...(kind !== 'keep' && { avatar: choice }) });
                toast('Your profile has changed');
                onDone();
            }}
        >
            <Field label="Name (optional)" name="name" autoComplete="name" defaultValue={profile.name === profile.handle ? '' : profile.name} maxLength={NAME_LENGTH} />
            <div className="grid gap-2">
                <Label htmlFor={id}>About you (optional)</Label>
                <Textarea id={id} name="bio" defaultValue={profile.bio} maxLength={BIO_LENGTH} />
            </div>
            <div className="grid gap-3">
                <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-3">
                    <div className="shrink-0">
                        <Choice title="Your picture" value={kind} options={kinds} onChange={setKind} />
                    </div>
                    <UserAvatar name={profile.name} picture={kind === 'keep' ? profile.avatar : choice && avatarAddress(choice)} className="size-14" textClassName="text-lg font-semibold" />
                </div>
                {kind === 'shader' && <ShaderPictures authorId={profile.id} value={shaderId} onChange={setShaderId} />}
                {kind === 'github' && <Field label="GitHub username" value={github} onChange={(event) => setGithub(event.target.value)} autoCapitalize="none" spellCheck={false} autoComplete="off" hint="It uses the picture that you have there" />}
            </div>
            <Choice title="Who can see your page" value={isPublic} options={VISIBILITY} onChange={setPublic} note={isPublic ? 'It has your public shaders, and what you tell here.' : 'Only you. Your public shaders are still in Explore, with your name.'} />
        </Form>
    );
}

/** The public shaders of someone, to choose one. */
function ShaderPictures({ authorId, value, onChange }: { authorId: string; value: string | null; onChange: (id: string) => void }) {
    const name = useId();
    const { data, failed } = useRequest(useCallback(async () => (await listCommunityShaders()).filter(({ author, picture }) => author.id === authorId && picture), [authorId]));
    if (failed) return <p className="text-muted-foreground">Your shaders could not be loaded.</p>;
    if (!data) return <p className="text-muted-foreground">Loading your shaders</p>;
    if (!data.length) return <p className="text-muted-foreground">You do not have any public shader yet.</p>;
    return (
        <fieldset className="grid max-h-52 grid-cols-[repeat(auto-fill,minmax(72px,1fr))] gap-2 overflow-y-auto rounded-lg border p-2">
            <legend className="sr-only">Your public shaders</legend>
            {data.map((shader) => (
                <label key={shader.id} title={shader.name} className="relative cursor-pointer">
                    <input type="radio" name={name} checked={shader.id === value} onChange={() => onChange(shader.id)} className="peer sr-only" />
                    <img src={shader.picture!} alt={shader.name} loading="lazy" className={cn('aspect-square w-full rounded-md object-cover peer-focus-visible:ring-3 peer-focus-visible:ring-ring/50', shader.id === value && 'outline-2 outline-offset-1 outline-foreground')} />
                </label>
            ))}
        </fieldset>
    );
}

import { useId, useState, type FormEvent } from 'react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { signIn, signInProblem } from '@/data/account';

const V1 = 'https://shaderhub.dev';

export function SignInDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
    return (
        <Dialog open={open} onOpenChange={onOpenChange}>
            <DialogContent className="gap-5 p-5">
                <DialogHeader>
                    <DialogTitle>Sign in</DialogTitle>
                    <DialogDescription>Use your account from shaderhub.dev.</DialogDescription>
                </DialogHeader>
                <SignInForm onDone={() => onOpenChange(false)} />
            </DialogContent>
        </Dialog>
    );
}

function SignInForm({ onDone }: { onDone: () => void }) {
    const id = useId();
    const [problem, setProblem] = useState<string | null>(null);
    const [busy, setBusy] = useState(false);

    const submit = async (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault();
        if (busy) return;
        const data = new FormData(event.currentTarget);
        setBusy(true);
        setProblem(null);
        try {
            const user = await signIn(String(data.get('email')).trim(), String(data.get('password')));
            toast(`Signed in as ${user.name}`);
            onDone();
        } catch (error) {
            setProblem(signInProblem(error));
            setBusy(false);
        }
    };

    return (
        <form onSubmit={(event) => void submit(event)} className="grid gap-4">
            <div className="grid gap-2">
                <Label htmlFor={`${id}-email`}>Email</Label>
                <Input id={`${id}-email`} name="email" type="email" autoComplete="username" required aria-describedby={problem ? `${id}-problem` : undefined} className="h-9" />
            </div>
            <div className="grid gap-2">
                <Label htmlFor={`${id}-password`}>Password</Label>
                <Input id={`${id}-password`} name="password" type="password" autoComplete="current-password" required aria-describedby={problem ? `${id}-problem` : undefined} className="h-9" />
            </div>
            {problem && (
                <p id={`${id}-problem`} role="alert" className="text-destructive">
                    {problem}
                </p>
            )}
            <Button type="submit" size="lg" aria-disabled={busy}>
                {busy ? 'Signing in' : 'Sign in'}
            </Button>
            <p className="text-muted-foreground">
                To create an account or change your password, use{' '}
                <a href={V1} target="_blank" rel="noopener" className="text-foreground underline underline-offset-4 hover:no-underline">
                    shaderhub.dev
                </a>{' '}
                for now.
            </p>
        </form>
    );
}

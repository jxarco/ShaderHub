import { Eye, EyeOff } from 'lucide-react';
import { useState } from 'react';
import { Field } from '@/components/form';
import { Button } from '@/components/ui/button';
import { PASSWORD_LENGTH } from '@/data/account';

/** It can be shown, which is better than writing it twice. */
export function PasswordField({ isNew = false, ...props }: { label: string; name: string; isNew?: boolean }) {
    const [shown, setShown] = useState(false);
    return (
        <Field
            type={shown ? 'text' : 'password'}
            autoComplete={isNew ? 'new-password' : 'current-password'}
            autoCapitalize="none"
            spellCheck={false}
            required
            minLength={isNew ? PASSWORD_LENGTH : undefined}
            hint={isNew ? `At least ${PASSWORD_LENGTH} characters` : undefined}
            {...props}
        >
            <Button type="button" variant="ghost" size="icon-sm" className="absolute top-1 right-1 text-muted-foreground" aria-label="Show the password" aria-pressed={shown} onClick={() => setShown(!shown)}>
                {shown ? <EyeOff /> : <Eye />}
            </Button>
        </Field>
    );
}

export const EmailField = (props: { defaultValue?: string; autoFocus?: boolean }) => <Field label="Email" name="email" type="email" autoComplete="username" required {...props} />;

export const HandleField = () => <Field label="Username" name="handle" autoFocus autoComplete="off" autoCapitalize="none" spellCheck={false} required hint="Everyone sees it, and it is in the address of your page" />;

import { useEffect, useState } from 'react';
import { accountProblem, verifyEmail, type EmailToken } from '@/data/account';
import { useEmailToken } from '@/hooks/use-email-token';
import { NoticePage } from '@/pages/notice-page';

const HOME = { to: '/', label: 'Go to the home page' };
const ACCOUNT = { to: '/account', label: 'Go to your account' };

/** Each link works once, and React can run an effect twice. */
const attempts = new Map<string, Promise<void>>();
function verifyOnce(token: EmailToken) {
    let attempt = attempts.get(token.secret);
    if (!attempt) attempts.set(token.secret, (attempt = verifyEmail(token)));
    return attempt;
}

/** Where the link of the first email leads. */
export function VerifyEmailPage() {
    const token = useEmailToken();
    const [result, setResult] = useState<{ problem: string | null } | null>(null);
    useEffect(() => {
        if (!token) return;
        verifyOnce(token).then(
            () => setResult({ problem: null }),
            (error: unknown) => setResult({ problem: accountProblem(error, 'link') })
        );
    }, [token]);

    if (!token) return <NoticePage title="This link is not complete" text="Open it again from the email, or ask for another one in your account." action={ACCOUNT} />;
    if (!result) {
        return (
            <main aria-busy="true" className="px-4 py-24 text-center text-muted-foreground">
                <title>Confirming your email - ShaderHub</title>
                <p role="status">Confirming your email</p>
            </main>
        );
    }
    if (result.problem) return <NoticePage title="Your email could not be confirmed" text={`${result.problem} You can ask for another link in your account.`} action={ACCOUNT} />;
    return <NoticePage title="Your email is confirmed" text="Thank you. There is nothing else to do." action={HOME} />;
}

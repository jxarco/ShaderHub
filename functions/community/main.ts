import { ENDPOINT, PROJECT } from '../../src/data/appwrite.ts';
import { act, Refusal } from './actions.ts';
import { createRequest, openDatabase } from './database.ts';

/** Where Appwrite calls this. `npm run function` uploads it. */

interface Call {
    req: { headers: Record<string, string | undefined>; bodyText: string };
    res: { json: (body: object, status?: number) => unknown };
    error: (message: string) => void;
}

function parse(body: string): unknown {
    try {
        return JSON.parse(body);
    } catch {
        return null;
    }
}

export default async function main({ req, res, error }: Call) {
    const { headers } = req;
    const endpoint = process.env.APPWRITE_FUNCTION_API_ENDPOINT ?? ENDPOINT;
    const connect = (credentials: Record<string, string>) => createRequest(endpoint, { 'X-Appwrite-Project': PROJECT, ...credentials });
    try {
        const answer = await act(parse(req.bodyText), {
            // The key and the user are written by Appwrite in every call, whatever the caller says. The key only lasts for this one
            db: openDatabase(connect({ 'X-Appwrite-Key': headers['x-appwrite-key'] ?? '' })),
            userId: headers['x-appwrite-user-id'] ?? '',
            isVerified: async () => {
                const account = await connect({ 'X-Appwrite-JWT': headers['x-appwrite-user-jwt'] ?? '' })<{ emailVerification: boolean }>('GET', '/account');
                return account.emailVerification === true;
            },
            now: Date.now()
        });
        return res.json(answer);
    } catch (reason) {
        if (reason instanceof Refusal) return res.json({ problem: reason.message }, reason.status);
        error(reason instanceof Error ? (reason.stack ?? reason.message) : String(reason));
        return res.json({}, 500);
    }
}

import type { Action, Answers } from '../../functions/community/actions';
import { AccountError } from './account-error';
import { FUNCTION } from './appwrite';
import { getConnection } from './connection';

type Asked<Name extends Action['action']> = Extract<Action, { action: Name }>;

/** What the function does not want to do, and why. */
export class Refused extends AccountError {
    status: number;
    constructor(status: number, problem: string) {
        super(problem);
        this.status = status;
    }
}

/** Browsers have no permission to change anything of the community: a function inside Appwrite does it, in functions/community. */
export async function ask<Name extends Action['action']>(action: Asked<Name>): Promise<Answers[Name]> {
    const { functions } = await getConnection();
    const { responseStatusCode: status, responseBody } = await functions.createExecution({ functionId: FUNCTION, body: JSON.stringify(action) }).catch((error: unknown) => {
        // The one that is missing is the function, not what it was asked for
        throw (error as { code?: unknown }).code === 404 ? Object.assign(new Error('There is no function'), { code: 503 }) : error;
    });
    if (status === 200) return JSON.parse(responseBody) as Answers[Name];
    if (status >= 400 && status < 500) throw new Refused(status, (JSON.parse(responseBody) as { problem: string }).problem);
    throw Object.assign(new Error(`The function answered ${status}`), { code: 500 });
}

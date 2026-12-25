import { Link } from 'react-router';
import { C, List, NotYet, Term } from './blocks';
import type { Section } from './contents';

const LINK = 'underline underline-offset-4 hover:no-underline';

export const COMMUNITY: Section = {
    id: 'community',
    title: 'Community',
    chapters: [
        {
            id: 'exploring',
            title: 'Exploring shaders',
            Body: () => (
                <>
                    <p>
                        <Link to="/explore" className={LINK}>
                            Explore
                        </Link>{' '}
                        has the public shaders of everyone. Search by name, author or tag, and share the address to share the search. Leave the mouse on a card to see it run.
                    </p>
                    <p>Any of them opens in the editor. The first change you make turns it into a copy of your own, saved in this browser. The original never changes.</p>
                </>
            )
        },
        {
            id: 'older-shaders',
            title: 'Shaders from before 1.0',
            Body: () => (
                <>
                    <p>Most of them run as they did. The ones that need compute, sound, video, cubemaps or the keyboard show the picture their author saved, and you can still read their code.</p>
                    <List>
                        <li>
                            <Term>They are always 16:9,</Term> as they were then. New shaders fill the space they have.
                        </li>
                        <li>
                            <Term>Pixels start at 0.5.</Term> <C>fragCoord</C> used to be half a pixel further.
                        </li>
                        <li>
                            <Term>The mouse uses real pixels.</Term> On screens with a high density, <C>iMouse</C> used to have a different size from <C>iResolution</C>.
                        </li>
                    </List>
                </>
            )
        },
        {
            id: 'accounts',
            title: 'Accounts and profiles',
            Body: () => (
                <>
                    <p>
                        Accounts from shaderhub.dev work here too. Each author has a page with their public shaders, at <C>/user/</C> and their name.
                    </p>
                    <p>
                        To create one, choose <Term>Sign in</Term> at the top of any page and then <Term>Create an account</Term>. Your username is in the address of your page, so everyone sees it. Your email is only for you: we send a link to confirm that it is yours, and another one if you forget your password.
                    </p>
                    <NotYet>Editing your profile, saving shaders to it, likes and writing comments do not work here yet.</NotYet>
                </>
            )
        }
    ]
};

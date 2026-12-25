import { Link } from 'react-router';
import candyTorus from '@/assets/home/candy-torus.jpg';
import hero from '@/assets/home/hero.avif';
import { CommunityCard } from '@/components/community-card';
import { LessonRow } from '@/components/lesson-row';
import { LivePicture } from '@/components/live-picture';
import { LocalShaders } from '@/components/local-shaders';
import { GRID } from '@/components/shader-grid';
import { SupportLink } from '@/components/support-link';
import { Button } from '@/components/ui/button';
import { createProject } from '@/format/templates';
import { useCommunity } from '@/hooks/use-community';
import { preferredLanguage } from '@/hooks/use-language';
import { useLivePreview } from '@/hooks/use-live-preview';
import { useOpenProject } from '@/hooks/use-open-project';
import { LESSONS, lessonPath } from '@/lessons';

const [FIRST_LESSON] = LESSONS;

/** The most liked ones of the community that run here. */
const FEATURED = ['68e8fe051bad6fe6b68f', '69989cdf43b33a8977e7', '69442f35840c4389dd53'];

const WIDTH = 'mx-auto w-full max-w-7xl px-4 lg:px-10';

export function HomePage() {
    return (
        <>
            <main>
                <title>ShaderHub - WebGPU and WebGL shader playground</title>
                <section className={`${WIDTH} flex flex-col gap-x-10 gap-y-10 pt-10 pb-12 md:flex-row md:items-center lg:gap-x-16`}>
                    <div className="min-w-0 flex-1">
                        <h1 className="mb-4.5 text-[clamp(38px,4.4vw,60px)] leading-[1.04] font-semibold tracking-[-0.035em] text-balance">See what your shader is doing</h1>
                        <p className="mb-7 max-w-[430px] text-lg leading-[1.55]">Write WGSL or GLSL, run it on a 3D model or the whole screen, and click any variable to see it.</p>
                        <div className="flex flex-wrap gap-3">
                            <Button asChild size="lg" className="px-3.5">
                                <Link to="/new">New shader</Link>
                            </Button>
                            <Button asChild size="lg" variant="outline" className="px-3.5">
                                <Link to={lessonPath(FIRST_LESSON)}>Start the first lesson</Link>
                            </Button>
                        </div>
                    </div>
                    <figure className="w-full max-w-[560px] self-center md:w-[41%]">
                        <img src={hero} width={1420} height={1100} alt="One torus cut in four bands, each showing a different variable of the same shader" className="h-auto w-full" />
                        {/* As wide as the lower end of each band */}
                        <figcaption className="mt-3 grid grid-cols-[16fr_24fr_25fr_35fr] text-center font-mono text-xs text-muted-foreground sm:text-sm">
                            <span>normal</span>
                            <span>uv</span>
                            <span>diffuse</span>
                            <span>color</span>
                        </figcaption>
                    </figure>
                </section>
                <LocalShaders className={`${WIDTH} pb-14`} />
                <section className={`${WIDTH} pb-14`}>
                    <div className="mb-5 flex items-baseline justify-between gap-4">
                        <h2 className="text-xl font-semibold tracking-tight">Featured</h2>
                        <Link to="/explore" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">
                            Explore all shaders
                        </Link>
                    </div>
                    <Featured />
                </section>
                <section className="border-t bg-card">
                    <div className={`${WIDTH} py-12`}>
                        <LessonRow lesson={FIRST_LESSON} lead="The first lesson.">
                            <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
                                <Button asChild size="lg" variant="outline" className="px-3.5">
                                    <Link to={lessonPath(FIRST_LESSON)}>Open the lesson</Link>
                                </Button>
                                <Link to="/learn" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">
                                    See all lessons
                                </Link>
                            </div>
                        </LessonRow>
                    </div>
                </section>
            </main>
            <footer className="border-t">
                <div className={`${WIDTH} flex flex-wrap items-center justify-between gap-x-6 gap-y-2 py-6 text-sm text-muted-foreground`}>
                    <p>ShaderHub is free to use, without ads.</p>
                    <SupportLink>Support it on Ko-fi</SupportLink>
                </div>
            </footer>
        </>
    );
}

function Featured() {
    const { shaders, failed } = useCommunity();
    return (
        <ul className={GRID}>
            <CandyTorus />
            {FEATURED.map((id) => {
                const shader = shaders?.find((shader) => shader.id === id);
                if (shader) return <CommunityCard key={id} shader={shader} />;
                // Without a connection, the rest of the page is still useful
                return shaders || failed ? null : <li key={id} aria-hidden className="aspect-video rounded-xl bg-secondary motion-safe:animate-pulse" />;
            })}
        </ul>
    );
}

/** Made from a template, so it opens in either language and without a connection. */
function CandyTorus() {
    const open = useOpenProject();
    const { active, handlers } = useLivePreview();
    const create = () => createProject('post', preferredLanguage(), 'Candy torus');
    return (
        <li {...handlers}>
            <button
                type="button"
                onClick={() => open(create(), { reuse: true })}
                className="group flex w-full flex-col gap-2.5 rounded-xl text-left outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
            >
                <LivePicture picture={candyTorus} active={active} load={create} />
                <span className="flex w-full items-center gap-2">
                    <span className="min-w-0 flex-1">
                        <span className="block truncate font-medium group-hover:underline group-hover:underline-offset-4">Candy torus</span>
                        <span className="text-sm text-muted-foreground">ShaderHub</span>
                    </span>
                    <span className="rounded-md border px-1.5 py-0.5 font-mono text-xs text-muted-foreground">Mesh</span>
                </span>
            </button>
        </li>
    );
}

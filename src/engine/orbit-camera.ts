import { mat4 } from 'wgpu-matrix';
import type { SceneState } from './types';

const FIELD_OF_VIEW = (40 * Math.PI) / 180;
/** Below this aspect ratio the view widens, so the model still fits in a narrow canvas. */
const FIT_ASPECT = 1.15;
const MAX_PITCH = Math.PI / 2 - 0.01;

/** Turns around the origin. */
export class OrbitCamera {
    private yaw = 0.45;
    private pitch = 0.6;
    private distance = 4.6;

    rotate(dx: number, dy: number) {
        this.yaw -= dx;
        this.pitch = Math.min(MAX_PITCH, Math.max(-MAX_PITCH, this.pitch + dy));
    }

    zoom(factor: number) {
        this.distance = Math.min(20, Math.max(1.8, this.distance * factor));
    }

    copy(other: OrbitCamera) {
        this.yaw = other.yaw;
        this.pitch = other.pitch;
        this.distance = other.distance;
    }

    scene(aspect: number): SceneState {
        const cameraPos = new Float32Array([
            this.distance * Math.cos(this.pitch) * Math.sin(this.yaw),
            this.distance * Math.sin(this.pitch),
            this.distance * Math.cos(this.pitch) * Math.cos(this.yaw)
        ]);
        const view = mat4.lookAt(cameraPos, [0, 0, 0], [0, 1, 0]);
        const fieldOfView = 2 * Math.atan(Math.tan(FIELD_OF_VIEW / 2) * Math.max(1, FIT_ASPECT / aspect));
        // Depth from 0 to 1. WebGL accepts it too: it only uses half of its range
        const projection = mat4.perspective(fieldOfView, aspect, 0.1, 100);
        return { model: mat4.identity(), view, projection, viewProjection: mat4.multiply(projection, view), cameraPos };
    }
}

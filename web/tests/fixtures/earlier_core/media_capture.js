// The earlier core's media_capture.js as the call page reads it: no `captureReasonWords`; `captureReason` is a string.
export { acquire, captureAvailability, captureReason, createCaptureLease, currentHolder, isLoopback, mediaFailure, releaseAll }
    from '../../../modules/media_capture.js';

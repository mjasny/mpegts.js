const assert = require('node:assert/strict');
const test = require('node:test');
const loadSource = require('./helpers/load-source.cjs');
const { annexB, h264 } = require('./helpers/video.cjs');

const toHex = (bytes) => Buffer.from(bytes).toString('hex');

test('TS H.264 SPS that fails to parse is dropped', () => {
    const TSDemuxer = loadSource()('demux/ts-demuxer.ts').default;
    const demuxer = new TSDemuxer({ ts_packet_size: 188, sync_offset: 0 }, {});
    demuxer.has_video_ = true;
    demuxer.onMediaInfo = () => {};
    demuxer.onTrackMetadata = () => {};
    // One frame per PES at 25 fps, in 90 kHz timestamps
    let index = 0;
    const frame = (...nalus) => {
        const timestamp = 90000 + 3600 * index++;
        demuxer.parseH264Payload(annexB(...nalus), timestamp, timestamp, 0, 0);
    };
    // Ends before seq_parameter_set_id, e.g. damaged on the way
    const truncatedSps = h264.handBuiltSps().subarray(0, 4);

    const nalus = [
        [h264.pps, h264.idr],
        [h264.nonIdr],
        [h264.pps, h264.idr]
    ];
    frame(truncatedSps, h264.handBuiltSps(), ...nalus[0]);
    frame(...nalus[1]);
    frame(truncatedSps, ...nalus[2]);

    // Without the length header of each NAL unit
    const samples = demuxer.video_track_.samples;
    assert.deepEqual(
        Array.from(samples, sample => Array.from(sample.units, unit => toHex(unit.data.subarray(4)))),
        nalus.map(units => units.map(toHex))
    );
});

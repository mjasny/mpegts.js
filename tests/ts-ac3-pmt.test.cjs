const assert = require('node:assert/strict');
const test = require('node:test');
const loadSource = require('./helpers/load-source.cjs');
const { concatBytes } = require('./helpers/bytes.cjs');
const { eac3 } = require('./helpers/ac3.cjs');
const { tsPackets, programTables, pes, tsChunk } = require('./helpers/ts.cjs');

const PRIVATE_STREAM_1 = 0xbd;

// Demuxes a program without video, with two PES packets of two frames on each of the audio
// streams, which are [PID, stream_id, frame] triples, and returns the [codec, sampling rate]
// of the audio track and the number of audio samples handed on
function demux(streams, audio) {
    const TSDemuxer = loadSource()('demux/ts-demuxer.ts').default;
    const demuxer = new TSDemuxer({ ts_packet_size: 188, sync_offset: 0 }, {});
    demuxer.onError = (type, info) => assert.fail(`${type}: ${info}`);
    demuxer.onMediaInfo = () => {};
    const result = { tracks: [], samples: 0 };
    demuxer.onTrackMetadata = (type, metadata) => {
        result.tracks.push([metadata.codec, metadata.audioSampleRate]);
    };
    demuxer.onDataAvailable = audioTrack => {
        result.samples += audioTrack.samples.length;
        audioTrack.samples = [];
        audioTrack.length = 0;
    };

    const counters = {};
    const packets = [programTables(counters, streams)];
    for (const pts of [90000, 99000]) {
        for (const [pid, streamId, frame] of audio) {
            packets.push(tsPackets(counters, pid, pes(streamId, pts, concatBytes(frame, frame), true)));
        }
    }
    demuxer.parseChunks(tsChunk(packets.flat()), 0);
    return result;
}

test('TS demuxer plays E-AC-3 of a program without video', () => {
    // E-AC-3 as ATSC A/52 carries it, with stream_type 0x87
    const result = demux([[0x87, 0x101]], [[0x101, PRIVATE_STREAM_1, eac3.frame44100]]);

    assert.deepEqual(result, { tracks: [['ec-3', 44100]], samples: 4 });
});

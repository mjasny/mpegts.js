const assert = require('node:assert/strict');
const test = require('node:test');
const loadSource = require('./helpers/load-source.cjs');
const { concatBytes } = require('./helpers/bytes.cjs');
const { ac3, eac3 } = require('./helpers/ac3.cjs');
const { mp3Frame } = require('./helpers/mp3.cjs');
const { tsPackets, programTables, pes, tsChunk } = require('./helpers/ts.cjs');

// DVB carries AC-3 and E-AC-3 as PES private data (stream_type 0x06), which an AC-3 (0x6A) or
// enhanced AC-3 (0x7A) descriptor tells apart from other private data (ETSI EN 300 468 Annex D),
// here without any of their optional fields
const PES_PRIVATE_DATA = 0x06;
const AC3_DESCRIPTOR = [0x6a, 1, 0];
const EAC3_DESCRIPTOR = [0x7a, 1, 0];
// ISO 639 language descriptor 'deu', which broadcasters put first
const LANGUAGE_DESCRIPTOR = [0x0a, 4, 0x64, 0x65, 0x75, 0];

const PRIVATE_STREAM_1 = 0xbd;
const MPEG_AUDIO_STREAM = 0xc0;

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

test('TS demuxer plays DVB AC-3, signalled by its descriptor', () => {
    const result = demux(
        [[PES_PRIVATE_DATA, 0x101, [...LANGUAGE_DESCRIPTOR, ...AC3_DESCRIPTOR]]],
        [[0x101, PRIVATE_STREAM_1, ac3.frame44100]]
    );

    assert.deepEqual(result, { tracks: [['ac-3', 44100]], samples: 4 });
});

test('TS demuxer plays DVB E-AC-3, signalled by its descriptor', () => {
    const result = demux([[PES_PRIVATE_DATA, 0x101, EAC3_DESCRIPTOR]], [[0x101, PRIVATE_STREAM_1, eac3.frame44100]]);

    assert.deepEqual(result, { tracks: [['ec-3', 44100]], samples: 4 });
});

test('TS demuxer plays the first of two DVB AC-3 streams, and other audio before or after DVB AC-3', () => {
    // Like the main audio and the audio description of a broadcast, at different sampling rates here
    const twoAc3Streams = demux(
        [[PES_PRIVATE_DATA, 0x101, AC3_DESCRIPTOR], [PES_PRIVATE_DATA, 0x102, AC3_DESCRIPTOR]],
        [[0x101, PRIVATE_STREAM_1, ac3.frame44100], [0x102, PRIVATE_STREAM_1, ac3.frame32000]]
    );
    const mpegAudioFirst = demux(
        [[0x03, 0x101], [PES_PRIVATE_DATA, 0x102, AC3_DESCRIPTOR]],
        [[0x101, MPEG_AUDIO_STREAM, mp3Frame([0xff, 0xfb, 0x90, 0x00], 417)], [0x102, PRIVATE_STREAM_1, ac3.frame32000]]
    );
    const mpegAudioLast = demux(
        [[PES_PRIVATE_DATA, 0x101, AC3_DESCRIPTOR], [0x03, 0x102]],
        [[0x101, PRIVATE_STREAM_1, ac3.frame32000], [0x102, MPEG_AUDIO_STREAM, mp3Frame([0xff, 0xfb, 0x90, 0x00], 417)]]
    );

    assert.deepEqual(twoAc3Streams, { tracks: [['ac-3', 44100]], samples: 4 });
    assert.deepEqual(mpegAudioFirst, { tracks: [['mp3', 44100]], samples: 4 });
    assert.deepEqual(mpegAudioLast, { tracks: [['mp3', 44100]], samples: 4 });
});

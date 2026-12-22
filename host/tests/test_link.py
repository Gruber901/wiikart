from wiikart import link


def test_crc_check_value():
    # CRC-16/CCITT-FALSE standard check value
    assert link.crc16_ccitt(b"123456789") == 0x29B1


def test_roundtrip_with_boot_noise_and_split_reads():
    d = link.Decoder()
    frame = link.encode_state(7, 0x0108, 0x200, 0x201, 0x268)
    stream = b"ets Jun  8 2016 00:22:57\r\n" + frame + link.encode(link.T_SYNC)
    got = []
    for i in range(0, len(stream), 3):
        got += d.feed(stream[i : i + 3])
    assert [f.type for f in got] == [link.T_STATE, link.T_SYNC]
    assert got[0].payload[0] == 7
    assert d.bad_crc == 0


def test_bad_crc_resyncs():
    d = link.Decoder()
    bad = bytearray(link.encode(link.T_LOG, b"hello"))
    bad[-1] ^= 0xFF
    frames = d.feed(bytes(bad) + link.encode(link.T_LOG, b"ok"))
    assert [f.payload for f in frames] == [b"ok"]
    assert d.bad_crc == 1

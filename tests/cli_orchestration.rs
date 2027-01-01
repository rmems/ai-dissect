mod support;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use support::{PARSER_HEX_FIXTURE, decode_hex_fixture, unique_temp_root, write_hex_checkpoint};

fn run_cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_xai-dissect"))
        .args(args)
        .output()
        .expect("run xai-dissect")
}

fn run_dissect_cli(ckpt: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_xai-dissect"))
        .env("RUST_LOG", "off")
        .args(["dissect", utf8(ckpt)])
        .args(args)
        .output()
        .expect("run dissect")
}

fn assert_cli_ok(label: &str, args: &[&str]) {
    let output = run_cli(args);
    assert!(
        output.status.success(),
        "{label} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn assert_cli_fails(label: &str, args: &[&str]) {
    let output = run_cli(args);
    assert!(
        !output.status.success(),
        "{label} should reject the incomplete hex fixture"
    );
}

fn hex_cli_paths(prefix: &str) -> (PathBuf, PathBuf) {
    let ckpt = write_hex_checkpoint(prefix);
    let out = unique_temp_root(&format!("{prefix}-out"));
    fs::create_dir_all(&out).expect("create output dir");
    (ckpt, out)
}

fn utf8(path: &Path) -> &str {
    path.to_str().expect("utf8 path")
}

fn assert_json_md(label: &str, ckpt: &str, json: &Path, md: &Path) {
    assert_cli_ok(
        label,
        &[label, ckpt, "--json", utf8(json), "--md", utf8(md)],
    );
}

fn run_inventory_tree(ckpt: &str, out: &Path) {
    let json = out.join("inventory.json");
    let md = out.join("inventory.md");
    let tree = out.join("tree");
    assert_cli_ok(
        "inventory",
        &[
            "inventory",
            ckpt,
            "--json",
            utf8(&json),
            "--md",
            utf8(&md),
            "--output-root",
            utf8(&tree),
            "--checkpoint-slug",
            "hex-fixture",
        ],
    );
    assert!(json.is_file());
}

#[test]
fn inventory_experts_and_stats_succeed_against_hex_fixture() {
    let (ckpt, out) = hex_cli_paths("cli-orch-inv");
    let ckpt_s = utf8(&ckpt);
    run_inventory_tree(ckpt_s, &out);
    assert_json_md(
        "experts",
        ckpt_s,
        &out.join("experts.json"),
        &out.join("experts.md"),
    );
    assert_cli_ok(
        "stats",
        &[
            "stats",
            ckpt_s,
            "--sample-values",
            "64",
            "--json",
            utf8(&out.join("stats.json")),
            "--md",
            utf8(&out.join("stats.md")),
        ],
    );
    let _ = fs::remove_dir_all(ckpt);
    let _ = fs::remove_dir_all(out);
}

#[test]
fn routing_saaq_and_dissect_succeed_against_hex_fixture() {
    let (ckpt, out) = hex_cli_paths("cli-orch-route");
    let ckpt_s = utf8(&ckpt);
    assert_json_md(
        "routing-report",
        ckpt_s,
        &out.join("routing.json"),
        &out.join("routing.md"),
    );
    assert_cli_ok(
        "saaq-readiness",
        &[
            "saaq-readiness",
            ckpt_s,
            "--sample-values",
            "64",
            "--json",
            utf8(&out.join("saaq.json")),
            "--md",
            utf8(&out.join("saaq.md")),
            "--manifest",
            utf8(&out.join("candidates.json")),
        ],
    );
    assert_cli_ok("dissect", &["dissect", ckpt_s]);
    let _ = fs::remove_dir_all(ckpt);
    let _ = fs::remove_dir_all(out);
}

#[test]
fn dissect_warns_by_default_and_fails_in_strict_mode_for_mixed_shards() {
    let ckpt = write_hex_checkpoint("cli-dissect-mixed");
    fs::write(ckpt.join("tensor0001.pkl"), b"not-a-pickle").expect("write garbage shard");
    let output = run_dissect_cli(&ckpt, &[]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("warn:") && stderr.contains("tensor0001.pkl"),
        "{stderr}"
    );
    assert!(stdout.contains("tensor0000.pkl"), "{stdout}");

    let strict = run_dissect_cli(&ckpt, &["--require-all-shards"]);
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(!strict.status.success(), "{stderr}");
    assert!(
        stderr.lines().any(|line| {
            line.contains("selected=2, parsed=1, failed=1")
                && line.contains("tensor0001.pkl")
                && line.contains("not a pickle protocol 4 stream")
        }),
        "{stderr}"
    );
    assert_eq!(strict.stdout, output.stdout);
    let _ = fs::remove_dir_all(ckpt);
}

#[test]
fn dissect_exits_nonzero_when_every_selected_shard_is_corrupt() {
    let ckpt = unique_temp_root("cli-dissect-corrupt");
    fs::create_dir_all(&ckpt).expect("create checkpoint dir");
    fs::write(ckpt.join("tensor0000.pkl"), b"not-a-pickle").expect("write shard");
    fs::write(ckpt.join("tensor0001.pkl"), b"also-garbage").expect("write shard");
    let output = run_dissect_cli(&ckpt, &[]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(
        stderr.contains("every selected shard failed to parse"),
        "{stderr}"
    );
    assert!(stderr.contains("tensor0000.pkl"), "{stderr}");
    assert!(stderr.contains("tensor0001.pkl"), "{stderr}");
    assert!(stderr.contains("warn:"), "{stderr}");

    let strict = run_dissect_cli(&ckpt, &["--require-all-shards"]);
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(!strict.status.success(), "{stderr}");
    assert!(
        stderr.lines().any(|line| {
            line.contains("selected=2, parsed=0, failed=2")
                && line.contains("tensor0000.pkl")
                && line.contains("tensor0001.pkl")
        }),
        "{stderr}"
    );
    let _ = fs::remove_dir_all(ckpt);
}

#[test]
fn dissect_strict_counts_shards_with_skipped_tensor_anchors_as_failed() {
    let ckpt = tempfile::tempdir().expect("create checkpoint dir");
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut malformed = valid.clone();
    let shape = malformed
        .windows(5)
        .position(|window| window == b"K\x02K\x04\x86")
        .expect("fixture shape tuple");
    // Keep the byte string intact and make its declared tensor shape smaller.
    malformed[shape + 3] = 3;
    let partial = pack_two_fixture_tensors(&valid, &malformed);
    fs::write(ckpt.path().join("tensor0000.pkl"), valid).expect("write valid shard");
    fs::write(ckpt.path().join("tensor0001.pkl"), malformed).expect("write malformed shard");
    fs::write(ckpt.path().join("tensor0002.pkl"), partial).expect("write partial shard");

    let default = run_dissect_cli(ckpt.path(), &[]);
    assert!(default.status.success());
    let stdout = String::from_utf8_lossy(&default.stdout);
    assert!(stdout.contains("(no tensors found)"), "{stdout}");

    let strict = run_dissect_cli(ckpt.path(), &["--require-all-shards"]);
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(!strict.status.success(), "{stderr}");
    assert!(
        stderr.lines().any(|line| {
            line.contains("selected=3, parsed=1, failed=2")
                && line.contains("tensor0001.pkl")
                && line.contains("tensor0002.pkl")
                && line.contains("shape/payload mismatch")
        }),
        "{stderr}"
    );
    let partial_warning = stderr
        .lines()
        .find(|line| line.starts_with("warn: ") && line.contains("tensor0002.pkl"))
        .expect("partial shard warning");
    assert!(
        partial_warning.contains("shape/payload mismatch"),
        "{partial_warning}"
    );
    let (_, partial_table) = stdout
        .split_once("tensor0002.pkl")
        .expect("partial shard output");
    assert!(partial_table.contains("(2, 4)"), "{partial_table}");
    assert_eq!(strict.stdout, default.stdout);
}

fn pack_two_fixture_tensors(first: &[u8], second: &[u8]) -> Vec<u8> {
    // Each source fixture is PROTO 4, a single FRAME, one tensor, then STOP.
    // Put the two tensor opcode sequences in a single MARK..TUPLE in one frame.
    const FRAME_BODY: usize = 11;
    let mut body = vec![b'('];
    for fixture in [first, second] {
        let tensor_ops = fixture.strip_suffix(b".").expect("fixture STOP");
        body.extend_from_slice(&tensor_ops[FRAME_BODY..]);
    }
    body.extend_from_slice(b"t.");

    framed_pickle(&[&body])
}

fn framed_pickle(frames: &[&[u8]]) -> Vec<u8> {
    let mut stream = b"\x80\x04".to_vec();
    for frame in frames {
        stream.push(0x95);
        stream.extend_from_slice(&(frame.len() as u64).to_le_bytes());
        stream.extend_from_slice(frame);
    }
    stream
}

fn strict_fixture(bytes: &[u8]) -> std::process::Output {
    let ckpt = tempfile::tempdir().expect("create checkpoint dir");
    fs::write(ckpt.path().join("tensor0000.pkl"), bytes).expect("write shard");
    run_dissect_cli(ckpt.path(), &["--require-all-shards"])
}

fn replace_fixture_bytes(body: &mut Vec<u8>, needle: &[u8], replacement: &[u8]) {
    let pos = body
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("fixture opcodes");
    body.splice(pos..pos + needle.len(), replacement.iter().copied());
}

#[test]
fn strict_retains_completed_rows_on_late_stream_errors() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let body = &valid[11..valid.len() - 1];
    for bytes in [
        valid[..valid.len() - 1].to_vec(),
        framed_pickle(&[body]),
        framed_pickle(&[body, b"\xff."]),
    ] {
        let output = strict_fixture(&bytes);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{stderr}");
        assert!(
            stderr.contains("selected=1, parsed=0, failed=1"),
            "{stderr}"
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
    }
}

fn assert_rejected_fixture_variants(cases: &[(&[u8], &[u8], &str)]) {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    for &(needle, replacement, reason) in cases {
        let mut body = valid[11..].to_vec();
        replace_fixture_bytes(&mut body, needle, replacement);
        let output = strict_fixture(&framed_pickle(&[&body]));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{reason}");
        assert!(stderr.contains(reason), "{stderr}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
    }
}

#[test]
fn strict_rejects_broken_constructors_and_incomplete_builds() {
    assert_rejected_fixture_variants(&[
        (b"\x93\x94\x8c\x02f4", b"N\x94\x8c\x02f4", "constructor"),
        (b"\x8c\x02f4", b"\x8c\x02i4", "unsupported dtype"),
        (b"\x8c\x02f4", b"C\x02f4", "Unicode dtype argument"),
        (b"R\x94(K\x01", b"R\x94K\x01", "missing pickle MARK"),
        (b"b\x89C", b"Nb\x89C", "dtype state"),
        (
            b"(K\x03\x8c\x01<",
            b"(K\xff\x8c\x01<",
            "dtype state version",
        ),
        (
            b"h\x03\x8c\x05dtype",
            b"h\x04\x8c\x05dtype",
            "dtype operand",
        ),
        (b"t\x94b.", b"t\x94N.", "ndarray"),
        (b"t\x94b.", b"N\x94b.", "ndarray"),
    ]);
}

#[test]
fn strict_rejects_invalid_shape_operands() {
    let bad_shapes: &[&[u8]] = &[
        b"N",
        b"]",
        b"}",
        b"\x8f",
        b"K\x02}\x86",
        b"\x8fK\x04\x86",
        b"F1.0\nK\x04\x86",
        b"Vx\nK\x04\x86",
        b"S'x'\nK\x04\x86",
        b"U\x01xK\x04\x86",
        b"T\x01\0\0\0xK\x04\x86",
        b"NK\x04\x86",
        b"\x8c\x01xK\x04\x86",
        b"K\x02\x8a\x09\x00\x00\x00\x00\x00\x00\x00\x80\x00\x86",
    ];
    for &shape in bad_shapes {
        assert_rejected_fixture_variants(&[(
            b"K\x02K\x04\x86",
            shape,
            "unrecognized ndarray shape operand",
        )]);
    }
    assert_rejected_fixture_variants(&[
        (b"K\x02K\x04\x86", b"h\xff", "unbound pickle memo slot 255"),
        (b"K\x02K\x04\x86", b"N\x89", "invalid ndarray dtype operand"),
    ]);
}

#[test]
fn strict_accepts_arrays_sharing_a_built_dtype() {
    let first = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut second = first.clone();
    replace_fixture_bytes(&mut second, b"K\x02K\x04\x86", b"K\x04K\x02\x86");
    let start = second.windows(2).position(|w| w == b"h\x03").unwrap();
    let end = second.windows(3).position(|w| w == b"b\x89C").unwrap();
    // Memo slot 15 was written after the first dtype's REDUCE and before its BUILD.
    for reference in [&b"h\x0f"[..], b"j\x0f\x00\x00\x00"] {
        let mut reused = second.clone();
        reused.splice(start..end + 1, reference.iter().copied());
        // Reuse _reconstruct, ndarray, (0,), and b"b" from the first array.
        let state = reused.windows(4).position(|w| w == b"R\x94(K").unwrap() + 2;
        reused.splice(11..state, b"h\x02h\x05h\x06h\x07\x87R".iter().copied());
        let output = strict_fixture(&pack_two_fixture_tensors(&first, &reused));
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("(2, 4)") && stdout.contains("(4, 2)"),
            "{stdout}"
        );
    }
}

#[test]
fn strict_resolves_a_direct_shape_reference() {
    let first = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut second = first.clone();
    // Slot 10 holds the first array's shape for reuse in the second array.
    replace_fixture_bytes(&mut second, b"K\x02K\x04\x86\x94", b"h\x0a");
    let output = strict_fixture(&pack_two_fixture_tensors(&first, &second));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout.matches("(2, 4)").count(), 2, "{stdout}");
}

#[test]
fn strict_resolves_shape_memoized_before_the_first_array() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut body = fixture[11..].to_vec();
    // The shape prefix occupies memo slot zero and shifts the numpy name to four.
    replace_fixture_bytes(&mut body, b"h\x03\x8c\x05dtype", b"h\x04\x8c\x05dtype");
    replace_fixture_bytes(&mut body, b"K\x02K\x04\x86\x94", b"h\x00");
    let output = strict_fixture(&framed_pickle(&[b"K\x02K\x04\x86\x940", &body]));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout.matches("(2, 4)").count(), 1, "{stdout}");
}

#[test]
fn strict_rejects_unsupported_ndarray_state_versions() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    for version in [2, 255] {
        let mut body = fixture[11..].to_vec();
        replace_fixture_bytes(
            &mut body,
            b"R\x94(K\x01",
            &[b'R', 0x94, b'(', b'K', version],
        );
        let output = strict_fixture(&framed_pickle(&[&body]));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "accepted version {version}");
        assert!(
            stderr.contains("unsupported ndarray state version"),
            "{stderr}"
        );
    }
}

#[test]
fn strict_requires_value_at_stop_after_pop() {
    for body in [&b"N0."[..], b"(N1.", b"NN\x860.", b"N(."] {
        let empty = strict_fixture(&framed_pickle(&[body]));
        assert!(!empty.status.success(), "{body:?}");
        assert!(String::from_utf8_lossy(&empty.stderr).contains("no result"));
    }

    for body in [&b"NN0."[..], b"N(N1.", b"NN\x860N."] {
        let output = strict_fixture(&framed_pickle(&[body]));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn strict_rejects_unbound_memo_reads_and_retains_completed_rows() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let tensor = &fixture[11..fixture.len() - 1];
    for read in [&b"h\xff."[..], b"j\xff\x00\x00\x00.", b"g255\n."] {
        for prefix in [&b""[..], tensor] {
            let output = strict_fixture(&framed_pickle(&[prefix, read]));
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{read:?}");
            assert!(stderr.contains("unbound pickle memo slot 255"), "{stderr}");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert_eq!(stdout.contains("(2, 4)"), !prefix.is_empty(), "{stdout}");
        }
    }
}

#[test]
fn strict_accepts_bound_memo_aliases_and_rejects_impossible_memo_writes() {
    for valid in [
        &b"N\x940h\x00q\x010h\x01."[..],
        b"Nq\x070j\x07\x00\x00\x00.",
        b"Nr\x00\x01\x00\x000j\x00\x01\x00\x00.",
        b"Np255\n0g255\n.",
    ] {
        // POP discards the stack value while leaving its memo entry.
        let output = strict_fixture(&framed_pickle(&[valid]));
        assert!(
            output.status.success(),
            "{valid:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    for invalid in [
        &b"\x94h\x00."[..],
        b"q\x00h\x00.",
        b"p0\ng0\n.",
        b"N1h\x00.",
    ] {
        let output = strict_fixture(&framed_pickle(&[invalid]));
        assert!(!output.status.success(), "{invalid:?}");
    }
}

#[test]
fn strict_checks_dictionary_pairs_above_the_mark() {
    for valid in [&b"(K\x01Nd."[..], b"}(K\x01Nu."] {
        let output = strict_fixture(&framed_pickle(&[valid]));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    for invalid in [&b"(K\x01d."[..], b"}(K\x01u."] {
        let output = strict_fixture(&framed_pickle(&[invalid]));
        assert!(!output.status.success(), "{invalid:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("odd number of pickle dictionary items")
        );
    }
}

#[test]
fn strict_preserves_a_rebound_dtype_memo_slot() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut first = fixture.clone();
    let mut second = fixture;
    // Slot 15 initially holds the dtype after REDUCE. Replace it with "<"
    // before BUILD, and have the second dtype use it as its byte order.
    replace_fixture_bytes(&mut first, b"\x8c\x01<\x94", b"\x8c\x01<\x94q\x0f");
    replace_fixture_bytes(&mut second, b"\x8c\x01<", b"g15\n");
    let output = strict_fixture(&pack_two_fixture_tensors(&first, &second));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout.matches("(2, 4)").count(), 2, "{stdout}");
}

#[test]
fn strict_matches_equivalent_numpy_reconstruction_operands() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let changes: &[(&[u8], &[u8])] = &[
        (
            b"_reconstruct\x94\x93",
            b"_reconstruct\x9400cnumpy._core.multiarray\n_reconstruct\n",
        ),
        (b"ndarray\x94\x93", b"ndarray\x9400cnumpy\nndarray\n"),
        (b"dtype\x94\x93", b"dtype\x9400cnumpy\ndtype\n"),
        (b"K\x00\x85", b"M\x00\x00\x85"),
        (b"K\x00\x85", b"J\x00\x00\x00\x00\x85"),
        (b"K\x00\x85", b"(K\x00t"),
        (b"\x93\x94\x8c\x05numpy", b"\x93\x94(\x8c\x05numpy"),
    ];
    for &(needle, replacement) in changes {
        let mut body = fixture[11..].to_vec();
        replace_fixture_bytes(&mut body, needle, replacement);
        if replacement == b"\x93\x94(\x8c\x05numpy" {
            replace_fixture_bytes(&mut body, b"C\x01b\x94\x87", b"C\x01b\x94t");
        }
        let output = strict_fixture(&framed_pickle(&[&body]));
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("(2, 4)"),
            "{needle:?} -> {replacement:?}\n{stdout}"
        );
    }
}

#[test]
fn strict_resolves_memoized_state_versions() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut body = valid[11..].to_vec();
    replace_fixture_bytes(&mut body, b"h\x03\x8c\x05dtype", b"h\x05\x8c\x05dtype");
    replace_fixture_bytes(&mut body, b"R\x94(K\x01", b"R\x94(h\x00");
    replace_fixture_bytes(
        &mut body,
        b"(K\x03\x8c\x01<",
        b"(j\x01\x00\x00\x00\x8c\x01<",
    );
    let output = strict_fixture(&framed_pickle(&[b"K\x01\x940K\x03\x940", &body]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
}

#[test]
fn strict_accepts_a_memoized_first_shape_dimension() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut body = valid[11..].to_vec();
    // Slot 250 memoizes the ndarray state version (1), reused as the first dim.
    replace_fixture_bytes(&mut body, b"R\x94(K\x01", b"R\x94(K\x01q\xfa");
    replace_fixture_bytes(&mut body, b"K\x02K\x04\x86", b"h\xfaK\x08\x86");
    let output = strict_fixture(&framed_pickle(&[&body]));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("(1, 8)"), "{stdout}");
}

#[test]
fn strict_accepts_a_memoized_dtype_argument_name() {
    let first = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut second = first.clone();
    // Slot 13 holds the first tensor's "f4" dtype argument string.
    replace_fixture_bytes(&mut second, b"\x8c\x02f4", b"h\x0d");
    let output = strict_fixture(&pack_two_fixture_tensors(&first, &second));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout.matches("(2, 4)").count(), 2, "{stdout}");
}

#[test]
fn strict_reports_a_large_dimension_on_a_zero_element_array() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut body = valid[11..].to_vec();
    replace_fixture_bytes(
        &mut body,
        b"K\x02K\x04\x86",
        b"K\x00\x8a\x05\x00\x00\x00\x80\x00\x86",
    );
    let data = body.windows(2).rposition(|w| w == [b'C', 32]).unwrap();
    body[data + 1] = 0;
    body.drain(data + 2..data + 34);
    let output = strict_fixture(&framed_pickle(&[&body]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("(0, 2147483648)"));
}

#[test]
fn strict_requires_a_class_operand_for_obj() {
    let valid = strict_fixture(&framed_pickle(&[b"(cbuiltins\nlist\no."]));
    assert!(
        valid.status.success(),
        "{}",
        String::from_utf8_lossy(&valid.stderr)
    );
    let invalid = strict_fixture(&framed_pickle(&[b"(o."]));
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("OBJ missing class operand"));
}

#[test]
fn strict_accepts_memoized_reconstruction_argument_tuple() {
    let literal = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut first = literal.clone();
    replace_fixture_bytes(
        &mut first,
        b"_reconstruct\x94\x93",
        b"_reconstruct\x9400cnumpy.core.multiarray\n_reconstruct\n",
    );
    let second = literal;
    let state = second.windows(4).position(|w| w == b"R\x94(K").unwrap() + 2;
    for args in [&b"h\x02h\x08R"[..], b"h\x02j\x08\x00\x00\x00R"] {
        let mut memoized = second.clone();
        memoized.splice(11..state, args.iter().copied());
        let output = strict_fixture(&pack_two_fixture_tensors(&first, &memoized));
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(stdout.matches("(2, 4)").count(), 2, "{stdout}");
    }
}

#[test]
fn strict_ignores_unrelated_reduce_before_dtype_metadata() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let body = &fixture[11..fixture.len() - 1];
    // A complex reduction followed by data with the same prefix as ndarray state.
    let before_dtype = b"cbuiltins\ncomplex\nK\x01K\x02\x86RK\x01Nh\x0c";
    let dtype_start = body.windows(4).position(|w| w == b"\x8c\x02f4").unwrap();
    let dtype_end = body.windows(3).position(|w| w == b"b\x89C").unwrap();
    let output = strict_fixture(&framed_pickle(&[
        b"(",
        body,
        before_dtype,
        &body[dtype_start..=dtype_end],
        b"\x87t.",
    ]));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout.matches("(2, 4)").count(), 1, "{stdout}");
}

#[test]
fn strict_rejects_invalid_dtype_byte_orders() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let cases: &[(&[u8], &str)] = &[
        (b"\x8c\x01>", "dtype byte order"),
        (b"\x8c\x01|", "dtype byte order"),
        (b"\x8c\x01?", "dtype byte order"),
        (b"h\x03", "dtype byte order"),
        (b"h\xff", "unbound pickle memo slot 255"),
        (b"j\xff\x00\x00\x00", "unbound pickle memo slot 255"),
    ];
    for &(order, reason) in cases {
        let mut body = valid[11..].to_vec();
        replace_fixture_bytes(&mut body, b"\x8c\x01<", order);
        let output = strict_fixture(&framed_pickle(&[&body]));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "accepted {order:?}");
        assert!(stderr.contains(reason), "{stderr}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
    }
}

#[test]
fn strict_retains_invalid_byte_order_for_reused_dtype() {
    let mut first = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut second = first.clone();
    replace_fixture_bytes(&mut first, b"\x8c\x01<", b"\x8c\x01>");
    replace_fixture_bytes(&mut second, b"K\x02K\x04\x86", b"K\x04K\x02\x86");
    let start = second.windows(2).position(|w| w == b"h\x03").unwrap();
    let end = second.windows(3).position(|w| w == b"b\x89C").unwrap();
    second.splice(start..end + 1, *b"h\x0f");
    let output = strict_fixture(&pack_two_fixture_tensors(&first, &second));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("skipped 2 tensor anchor(s)"), "{stderr}");
    assert!(stderr.contains("dtype byte order"), "{stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !stdout.contains("(2, 4)") && !stdout.contains("(4, 2)"),
        "{stdout}"
    );
}

#[test]
fn strict_accepts_memoized_little_endian_and_byte_order_free_int8() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut second = valid.clone();
    for order in [&b"h\x10"[..], b"j\x10\x00\x00\x00"] {
        second.clone_from(&valid);
        // Slot 16 holds the first dtype's "<" byte-order string.
        replace_fixture_bytes(&mut second, b"\x8c\x01<", order);
        let output = strict_fixture(&pack_two_fixture_tensors(&valid, &second));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout)
                .matches("(2, 4)")
                .count(),
            2
        );
    }

    let mut body = valid[11..].to_vec();
    replace_fixture_bytes(&mut body, b"\x8c\x02f4", b"\x8c\x02i1");
    replace_fixture_bytes(&mut body, b"\x8c\x01<", b"\x8c\x01|");
    replace_fixture_bytes(&mut body, b"K\x02K\x04\x86", b"K\x08K\x04\x86");
    let output = strict_fixture(&framed_pickle(&[&body]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("(8, 4)"));
}

#[test]
fn strict_accepts_standalone_dtype_and_unrelated_reduction() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let body = &fixture[11..fixture.len() - 1];
    let dtype_start = body.windows(4).position(|w| w == b"\x8c\x02f4").unwrap();
    let dtype_end = body.windows(3).position(|w| w == b"b\x89C").unwrap();
    let mut with_metadata = body.to_vec();
    with_metadata.extend_from_slice(b"}\x8c\x0fpreferred_dtypeh\x0c");
    let mut dtype = body[dtype_start..=dtype_end].to_vec();
    replace_fixture_bytes(&mut dtype, b"\x8c\x02f4", b"\x8c\x02i1");
    replace_fixture_bytes(&mut dtype, b"\x8c\x01<", b"\x8c\x01|");
    with_metadata.extend_from_slice(&dtype);
    with_metadata.extend_from_slice(b"s\x86.");
    let standalone = strict_fixture(&framed_pickle(&[&with_metadata]));
    assert!(
        standalone.status.success(),
        "{}",
        String::from_utf8_lossy(&standalone.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&standalone.stdout)
            .matches("(2, 4)")
            .count(),
        1
    );

    let unrelated = b"cbuiltins\nslice\n\x8c\x02f4\x89\x88\x87R\x86.";
    let output = strict_fixture(&framed_pickle(&[body, unrelated]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout)
            .matches("(2, 4)")
            .count(),
        1
    );
}

#[test]
fn strict_does_not_report_a_popped_shape() {
    let first = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut second = first.clone();
    replace_fixture_bytes(
        &mut second,
        b"K\x02K\x04\x86\x94h\x03\x8c\x05dtype\x94\x93\x94",
        b"K\x04K\x02\x86\x940h\x0ah\x0c",
    );
    let output = strict_fixture(&pack_two_fixture_tensors(&first, &second));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(!stdout.contains("(4, 2)"), "{stdout}");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout.matches("(2, 4)").count(), 2, "{stdout}");
}

#[test]
fn strict_distinguishes_memoized_metadata_from_dtype_constructors() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut body = valid[11..valid.len() - 1].to_vec();
    // Slot 3 is an ordinary dictionary key. Slot 12 is numpy.dtype.
    body.extend_from_slice(b"}h\x03\x8c\x02f4s\x86.");
    let output = strict_fixture(&framed_pickle(&[&body]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout)
            .matches("(2, 4)")
            .count(),
        1
    );

    let mut second = valid.clone();
    replace_fixture_bytes(&mut second, b"h\x03\x8c\x05dtype\x94\x93\x94", b"h\x0c");
    let output = strict_fixture(&pack_two_fixture_tensors(&valid, &second));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout)
            .matches("(2, 4)")
            .count(),
        2
    );
}

#[test]
fn strict_decodes_mark_valued_dimensions_at_opcode_boundaries() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut body = valid[11..].to_vec();
    replace_fixture_bytes(&mut body, b"K\x02K\x04\x86", b"(K\x01K\x01K\x01K\x28t");
    let data = body.windows(2).rposition(|w| w == [b'C', 32]).unwrap();
    body[data + 1] = 160;
    body.splice(data + 2..data + 34, [0; 160]);
    let output = strict_fixture(&framed_pickle(&[&body]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("(1, 1, 1, 40)"));
}

#[test]
fn strict_decodes_small_dimensions_from_long_operands() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    for dim in [&b"\x8a\x01\x04"[..], b"\x8b\x01\x00\x00\x00\x04"] {
        let mut body = valid[11..].to_vec();
        replace_fixture_bytes(&mut body, b"K\x04\x86", &[dim, b"\x86"].concat());
        let output = strict_fixture(&framed_pickle(&[&body]));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
    }
}

#[test]
fn dissect_strict_requires_a_complete_stream_and_a_stop_opcode() {
    let ckpt = tempfile::tempdir().expect("create checkpoint dir");
    let shard = ckpt.path().join("tensor0000.pkl");
    for bytes in [
        &b"\x80\x04"[..],
        b"\x80\x04.",
        b"\x80\x04C\x02x.", // The period is part of the byte string.
        b"\x80\x04\x95\x08\x00\x00\x00\x00\x00\x00\x00N.",
        b"\x80\x04B\x03\x00",
        b"\x80\x04N.N.",
    ] {
        fs::write(&shard, bytes).expect("write incomplete fixture");
        assert!(run_dissect_cli(ckpt.path(), &[]).status.success());
        let strict = run_dissect_cli(ckpt.path(), &["--require-all-shards"]);
        let stderr = String::from_utf8_lossy(&strict.stderr);
        assert!(!strict.status.success(), "{bytes:?}");
        assert!(
            stderr.contains("selected=1, parsed=0, failed=1"),
            "{stderr}"
        );
    }
    fs::write(shard, b"\x80\x04N.").expect("write complete tensor-free stream");
    assert!(
        run_dissect_cli(ckpt.path(), &["--require-all-shards"])
            .status
            .success()
    );
}

#[test]
fn dissect_strict_respects_frame_boundaries_and_skips_unrelated_operands() {
    let ckpt = tempfile::tempdir().expect("create checkpoint dir");
    let shard = ckpt.path().join("tensor0000.pkl");
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let body = &valid[11..valid.len() - 1];
    let data = body.windows(2).rposition(|w| w == [b'C', 32]).unwrap();
    let shape = body
        .windows(5)
        .position(|w| w == b"K\x02K\x04\x86")
        .unwrap();
    let tag = body.windows(4).position(|w| w == b"\x8c\x02f4").unwrap();
    // Split between dimensions, before the dtype, and before the payload.
    // The extra bytes and string are both popped before STOP.
    let suffix = b"C\x04\x8c\x02f40\x8c\x02i10.";
    let framed = framed_pickle(&[
        &body[..shape + 2],
        &body[shape + 2..tag],
        &body[tag..data],
        &body[data..],
        suffix,
    ]);
    fs::write(&shard, framed).expect("write split fixture");
    let strict = run_dissect_cli(ckpt.path(), &["--require-all-shards"]);
    assert!(
        strict.status.success(),
        "{}",
        String::from_utf8_lossy(&strict.stderr)
    );
    assert!(String::from_utf8_lossy(&strict.stdout).contains("(2, 4)"));

    // A byte string cannot extend out of its frame, even when all of its
    // bytes are present in the file.
    let mut crossing = valid;
    crossing[3..11].copy_from_slice(&((data + 6) as u64).to_le_bytes());
    fs::write(shard, crossing).expect("write frame crossing");
    let strict = run_dissect_cli(ckpt.path(), &["--require-all-shards"]);
    assert!(!strict.status.success());
    assert!(String::from_utf8_lossy(&strict.stderr).contains("crosses its FRAME boundary"));
}

#[test]
fn dissect_strict_rejects_a_payload_claim_extending_into_another_frame() {
    let ckpt = tempfile::tempdir().expect("create checkpoint dir");
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let body = &valid[11..valid.len() - 1];
    let mut first = vec![b'('];
    first.extend_from_slice(body);
    let mut second = body.to_vec();
    // Keep the second diagnostic from the review case: a mismatched shape.
    let second_shape = second
        .windows(5)
        .position(|w| w == b"K\x02K\x04\x86")
        .unwrap();
    second[second_shape + 3] = 3;
    second.extend_from_slice(b"t.");
    let shape = first
        .windows(5)
        .position(|w| w == b"K\x02K\x04\x86")
        .unwrap();
    let data = first.windows(2).rposition(|w| w == [b'C', 32]).unwrap();
    // Shape and length agree, but the claimed data runs into the next frame.
    first[shape + 3] = 26;
    first[data + 1] = 208;
    let overlapping = framed_pickle(&[&first, &second]);
    fs::write(ckpt.path().join("tensor0000.pkl"), overlapping).expect("write overlap fixture");
    let strict = run_dissect_cli(ckpt.path(), &["--require-all-shards"]);
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(!strict.status.success(), "{stderr}");
    assert!(stderr.contains("crosses its FRAME boundary"), "{stderr}");
    assert!(
        stderr.contains("selected=1, parsed=0, failed=1"),
        "{stderr}"
    );
}

#[test]
fn dissect_strict_does_not_borrow_the_next_arrays_payload() {
    let ckpt = tempfile::tempdir().expect("create checkpoint dir");
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut missing = valid.clone();
    replace_fixture_bytes(&mut missing, b"K\x02K\x04\x86", b"K\x04K\x02\x86");
    let data = missing.windows(2).rposition(|w| w == [b'C', 32]).unwrap();
    missing.splice(data..data + 34, *b"N");
    let partial = pack_two_fixture_tensors(&missing, &valid);
    let first_tag = partial.windows(4).position(|w| w == b"\x8c\x02f4").unwrap();
    fs::write(ckpt.path().join("tensor0000.pkl"), partial).expect("write partial fixture");

    let strict = run_dissect_cli(ckpt.path(), &["--require-all-shards"]);
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(!strict.status.success(), "{stderr}");
    assert!(stderr.contains("missing ndarray payload"), "{stderr}");
    assert!(
        stderr.contains(&format!("first at {first_tag:#x}")),
        "{stderr}"
    );
    assert!(
        stderr.contains("selected=1, parsed=0, failed=1"),
        "{stderr}"
    );
    let stdout = String::from_utf8_lossy(&strict.stdout);
    assert_eq!(stdout.matches("(2, 4)").count(), 1, "{stdout}");
    assert!(!stdout.contains("(4, 2)"), "{stdout}");
}

#[test]
fn strict_resolves_memoized_fortran_flags() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    for read in [b"h\xfa".as_slice(), b"j\xfb\0\0\0", b"g250\n", b"h\x03"] {
        let mut body = fixture[11..].to_vec();
        // Save the dtype constructor's False and True in slots 250 and 251.
        replace_fixture_bytes(&mut body, b"\x89\x88\x87", b"\x89q\xfa\x88q\xfb\x87");
        replace_fixture_bytes(
            &mut body,
            b"b\x89C",
            &[b"b".as_slice(), read, b"C"].concat(),
        );
        let output = strict_fixture(&framed_pickle(&[&body]));
        let stderr = String::from_utf8_lossy(&output.stderr);
        if read == b"h\x03" {
            // The numpy module name is not a boolean.
            assert!(
                !output.status.success() && stderr.contains("missing ndarray fortran flag"),
                "{stderr}"
            );
        } else {
            assert!(output.status.success(), "{stderr}");
            assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
        }
    }
}

#[test]
fn strict_groups_shared_quantized_payloads_in_array_order() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    // Store scales before weights, both before the wrapper. Neither byte
    // position reflects where the corresponding ndarray occurs.
    let mut body = b"(".to_vec();
    let mut array = fixture[11..fixture.len() - 1].to_vec();
    let start = array.windows(2).rposition(|w| w == b"C\x20").unwrap();
    let scales_offset = 11 + body.len() + 2;
    body.extend_from_slice(&array[start..start + 34]);
    body.extend_from_slice(b"q\xfaC\x20");
    let weight_offset = 11 + body.len();
    body.extend_from_slice(&[0; 32]);
    body.extend_from_slice(b"q\xfb\x8c\x08__main__\x94\x8c\x13QuantizedWeight8bit\x94\x93)\x81}(");
    // Four additional memo entries precede the fixture's numpy module.
    replace_fixture_bytes(&mut array, b"h\x03\x8c\x05dtype", b"h\x07\x8c\x05dtype");
    array.splice(start..start + 34, *b"h\xfa");
    let mut weight = array.clone();
    replace_fixture_bytes(&mut weight, b"h\xfa", b"h\xfb");
    replace_fixture_bytes(&mut weight, b"\x8c\x02f4", b"\x8c\x02i1");
    replace_fixture_bytes(&mut weight, b"\x8c\x01<", b"\x8c\x01|");
    replace_fixture_bytes(&mut weight, b"K\x02K\x04\x86", b"K\x08K\x04\x86");
    body.extend_from_slice(b"\x8c\x06weight");
    body.extend(weight);
    body.extend_from_slice(b"\x8c\x06scales");
    body.extend(array);
    body.extend_from_slice(b"ubt.");
    let output = strict_fixture(&framed_pickle(&[&body]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let rows: Vec<_> = stdout
        .lines()
        .filter(|line| line.contains("quant."))
        .collect();
    assert_eq!(rows.len(), 2, "{stdout}");
    assert!(
        rows[0].contains("quant.weight") && rows[0].contains(&format!("{weight_offset:#x}")),
        "{stdout}"
    );
    assert!(
        rows[1].contains("quant.scales") && rows[1].contains(&format!("{scales_offset:#x}")),
        "{stdout}"
    );
}

#[test]
fn strict_reuses_payload_bytes_without_scanning_values_as_dtypes() {
    let mut first = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let start = first.windows(2).rposition(|w| w == b"C\x20").unwrap();
    first[start + 2..start + 6].copy_from_slice(b"\x8c\x02i1");
    let mut second = first.clone();
    first.splice(start + 34..start + 34, *b"q\xfa");
    for read in [b"h\xfa".as_slice(), b"j\xfa\0\0\0", b"g250\n"] {
        let mut reused = second.clone();
        reused.splice(start..start + 34, read.iter().copied());
        let output = strict_fixture(&pack_two_fixture_tensors(&first, &reused));
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(stdout.matches("(2, 4)").count(), 2, "{stdout}");
        // The outer MARK adds one byte before the two-byte SHORT_BINBYTES header.
        let offset = format!("{:#x}", start + 3);
        assert_eq!(stdout.matches(&offset).count(), 2, "{stdout}");
    }
    // A memoized Unicode dtype string is not a byte payload.
    second.splice(start..start + 34, *b"h\x0d");
    let output = strict_fixture(&pack_two_fixture_tensors(&first, &second));
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("missing ndarray payload"));
}

#[test]
fn strict_reports_incomplete_shape_and_malformed_placeholder() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    for (needle, replacement, reason) in [
        (
            b"K\x02K\x04\x86".as_slice(),
            b"h\xfa".as_slice(),
            "unrecognized ndarray shape operand",
        ),
        (b"K\0\x85", b"N\x85", "invalid ndarray reconstruction"),
    ] {
        let mut body = valid[11..].to_vec();
        replace_fixture_bytes(&mut body, b"R\x94(K\x01", b"R\x94(K\x01q\xfa");
        replace_fixture_bytes(&mut body, needle, replacement);
        let output = strict_fixture(&framed_pickle(&[&body]));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && stderr.contains(reason),
            "{reason}: {stderr}"
        );
        assert!(!String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
    }
}

#[test]
fn strict_memoizes_the_operand_restored_by_pop() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut body = valid[11..].to_vec();
    replace_fixture_bytes(&mut body, b"R\x94(K\x01", b"R\x94(h\xfa");
    // The extra memo entry moves the fixture's numpy module from slot 3 to 4.
    replace_fixture_bytes(&mut body, b"h\x03\x8c\x05dtype", b"h\x04\x8c\x05dtype");
    let output = strict_fixture(&framed_pickle(&[b"K\x01N0q\xfa0", &body]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
}

#[test]
fn dissect_strict_accepts_dtype_like_bytes_in_tensor_payload() {
    let ckpt = tempfile::tempdir().expect("create checkpoint dir");
    let mut valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let payload_start = valid
        .windows(2)
        .rposition(|window| window == [b'C', 32])
        .expect("fixture payload length")
        + 2;
    // Change one f32 value while leaving the pickle structure and shape intact.
    valid[payload_start..payload_start + 4].copy_from_slice(b"\x8c\x02f4");
    fs::write(ckpt.path().join("tensor0000.pkl"), valid).expect("write shard");

    let default = run_dissect_cli(ckpt.path(), &[]);
    assert!(default.status.success());
    assert!(String::from_utf8_lossy(&default.stdout).contains("(2, 4)"));
    let strict = run_dissect_cli(ckpt.path(), &["--require-all-shards"]);
    assert!(
        strict.status.success(),
        "{}",
        String::from_utf8_lossy(&strict.stderr)
    );
    assert_eq!(strict.stdout, default.stdout);
}

#[test]
fn dissect_succeeds_in_both_modes_when_all_shards_parse() {
    let ckpt = write_hex_checkpoint("cli-dissect-all-valid");
    fs::copy(ckpt.join("tensor0000.pkl"), ckpt.join("tensor0001.pkl")).expect("copy valid shard");
    let default = run_dissect_cli(&ckpt, &[]);
    let strict = run_dissect_cli(&ckpt, &["--require-all-shards"]);
    for output in [&default, &strict] {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("tensor0000.pkl"), "{stdout}");
        assert!(stdout.contains("tensor0001.pkl"), "{stdout}");
    }
    assert_eq!(strict.stdout, default.stdout);
    let _ = fs::remove_dir_all(ckpt);
}

#[test]
fn dissect_strict_checks_only_shards_selected_by_prefix() {
    let ckpt = write_hex_checkpoint("cli-dissect-prefix");
    fs::rename(ckpt.join("tensor0000.pkl"), ckpt.join("chosen0000.pkl"))
        .expect("rename valid shard");
    fs::write(ckpt.join("tensor0000.pkl"), b"not-a-pickle").expect("write excluded shard");
    let output = run_dissect_cli(&ckpt, &["--prefix", "chosen", "--require-all-shards"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(!stderr.contains("tensor0000.pkl"), "{stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("chosen0000.pkl"), "{stdout}");
    let _ = fs::remove_dir_all(ckpt);
}

#[test]
fn dissect_strict_sorts_shards_before_limiting() {
    let ckpt = tempfile::tempdir().expect("create checkpoint dir");
    fs::write(ckpt.path().join("tensor0002.pkl"), b"not-a-pickle").expect("write excluded shard");
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    fs::write(ckpt.path().join("tensor0001.pkl"), &valid).expect("write second shard");
    fs::write(ckpt.path().join("tensor0000.pkl"), &valid).expect("write first shard");

    let output = run_dissect_cli(ckpt.path(), &["--limit", "1", "--require-all-shards"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(!stderr.contains("tensor0002.pkl"), "{stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("tensor0000.pkl"), "{stdout}");
    assert!(!stdout.contains("tensor0001.pkl"), "{stdout}");
}

#[test]
fn dissect_preserves_empty_selection_and_missing_prefix_in_both_modes() {
    let ckpt = tempfile::tempdir().expect("create checkpoint dir");
    fs::write(ckpt.path().join("tensor0000.pkl"), b"not-a-pickle").expect("write unselected shard");
    for mode in [&[][..], &["--require-all-shards"][..]] {
        let empty = run_dissect_cli(ckpt.path(), &[mode, &["--limit", "0"]].concat());
        let stderr = String::from_utf8_lossy(&empty.stderr);
        assert!(empty.status.success(), "{stderr}");
        assert!(empty.stdout.is_empty());
        assert!(!stderr.contains("tensor0000.pkl"), "{stderr}");

        let no_match = run_dissect_cli(
            ckpt.path(),
            &[mode, &["--limit", "0", "--prefix", "missing"]].concat(),
        );
        let stderr = String::from_utf8_lossy(&no_match.stderr);
        assert!(!no_match.status.success(), "{stderr}");
        assert!(stderr.contains("no shards found"), "{stderr}");
        assert!(stderr.contains("with prefix 'missing'"), "{stderr}");
    }
}

#[test]
fn strict_accepts_memoized_dtype_constructor_flags() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut first = valid.clone();
    // Memoize the constructor's False in slot 251.
    replace_fixture_bytes(
        &mut first,
        b"\x8c\x02f4\x94\x89",
        b"\x8c\x02f4\x94\x89q\xfb",
    );
    let mut second = valid;
    replace_fixture_bytes(&mut second, b"\x8c\x02f4\x94\x89", b"\x8c\x02f4\x94h\xfb");
    let output = strict_fixture(&pack_two_fixture_tensors(&first, &second));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout.matches("(2, 4)").count(), 2, "{stdout}");
}

#[test]
fn strict_rejects_a_reconstructed_ndarray_without_state() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut body = valid[11..valid.len() - 1].to_vec();
    let end = body
        .windows(2)
        .position(|window| window == b"R\x94")
        .expect("reconstruct REDUCE")
        + 2;
    body.truncate(end);
    body.push(b'.');
    let output = strict_fixture(&framed_pickle(&[&body]));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("incomplete ndarray state"), "{stderr}");
    assert!(!String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
}

#[test]
fn strict_accepts_textual_integer_metadata_operands() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    for shape in [&b"I2\nI4\n\x86"[..], b"L2L\nL4L\n\x86", b"L2\nL4\n\x86"] {
        let mut body = valid[11..].to_vec();
        replace_fixture_bytes(&mut body, b"K\x02K\x04\x86", shape);
        let output = strict_fixture(&framed_pickle(&[&body]));
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
    }

    let mut body = valid[11..].to_vec();
    replace_fixture_bytes(&mut body, b"R\x94(K\x01", b"R\x94(I1\n");
    let output = strict_fixture(&framed_pickle(&[&body]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
}

#[test]
fn strict_ignores_wrapper_signatures_inside_byte_operands() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut array = fixture[11..fixture.len() - 1].to_vec();
    replace_fixture_bytes(&mut array, b"\x8c\x02f4", b"\x8c\x02i1");
    replace_fixture_bytes(&mut array, b"\x8c\x01<", b"\x8c\x01|");
    replace_fixture_bytes(&mut array, b"K\x02K\x04\x86", b"K\x08K\x04\x86");
    let mut body = b"(C\x21\x8c\x08__main__\x94\x8c\x13QuantizedWeight8bit\x94".to_vec();
    body.extend_from_slice(&array);
    body.extend_from_slice(b"t.");
    let output = strict_fixture(&framed_pickle(&[&body]));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!stdout.contains("quant.weight"), "{stdout}");
    assert!(stdout.contains("tensor"), "{stdout}");
}

#[test]
fn strict_reports_an_earlier_reconstruction_missing_its_state() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let body = &fixture[11..fixture.len() - 1];
    let reconstruct_end = body
        .windows(2)
        .position(|window| window == b"R\x94")
        .expect("reconstruct REDUCE")
        + 2;
    let mut packed = b"(".to_vec();
    packed.extend_from_slice(&body[..reconstruct_end]);
    packed.extend_from_slice(b"(K\x011");
    packed.extend_from_slice(body);
    packed.extend_from_slice(b"t.");
    let output = strict_fixture(&framed_pickle(&[&packed]));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("incomplete ndarray state"), "{stderr}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
}

#[test]
fn strict_validates_resolved_dtype_state_integer_fields() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut invalid = valid[11..].to_vec();
    replace_fixture_bytes(&mut invalid, b"K\x00t\x94b\x89C", b"Iabc\nt\x94b\x89C");
    let output = strict_fixture(&framed_pickle(&[&invalid]));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(
        stderr.contains("malformed dtype state tuple or BUILD"),
        "{stderr}"
    );

    let mut first = valid.clone();
    replace_fixture_bytes(&mut first, b"K\x00t\x94b\x89C", b"K\x00q\xfbt\x94b\x89C");
    let mut second = valid;
    replace_fixture_bytes(&mut second, b"K\x00t\x94b\x89C", b"h\xfbt\x94b\x89C");
    let output = strict_fixture(&pack_two_fixture_tensors(&first, &second));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stdout.matches("(2, 4)").count(), 2, "{stdout}");
}

#[test]
fn strict_accepts_memoized_dtype_nones_and_protocol0_booleans() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut memoized_nones = valid[11..].to_vec();
    replace_fixture_bytes(&mut memoized_nones, b"\x94NNNJ", b"\x94Nq\xfah\xfah\xfaJ");
    let output = strict_fixture(&framed_pickle(&[&memoized_nones]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));

    let mut booleans = valid[11..].to_vec();
    replace_fixture_bytes(&mut booleans, b"\x89\x88\x87", b"I00\nI01\n\x87");
    let output = strict_fixture(&framed_pickle(&[&booleans]));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("(2, 4)"));
}

#[test]
fn strict_rejects_invalid_unicode_operand_encoding() {
    let valid = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut body = valid[11..valid.len() - 1].to_vec();
    body.extend_from_slice(b"\x8c\x01\xff\x86.");
    let output = strict_fixture(&framed_pickle(&[&body]));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(
        stderr.contains("invalid Unicode operand encoding"),
        "{stderr}"
    );
}

#[test]
fn strict_ignores_a_popped_wrapper_class_reference() {
    let fixture = decode_hex_fixture(PARSER_HEX_FIXTURE);
    let mut array = fixture[11..].to_vec();
    replace_fixture_bytes(&mut array, b"\x8c\x02f4", b"\x8c\x02i1");
    replace_fixture_bytes(&mut array, b"\x8c\x01<", b"\x8c\x01|");
    replace_fixture_bytes(&mut array, b"K\x02K\x04\x86", b"K\x08K\x04\x86");
    let mut body = b"c__main__\nQuantizedWeight8bit\n0".to_vec();
    body.extend_from_slice(&array);
    let output = strict_fixture(&framed_pickle(&[&body]));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!stdout.contains("quant.weight"), "{stdout}");
    assert!(stdout.contains("tensor"), "{stdout}");
}

#[test]
fn planning_commands_fail_closed_against_hex_fixture() {
    let ckpt = write_hex_checkpoint("cli-orch-plan");
    let ckpt_s = utf8(&ckpt);
    assert_cli_fails("pilot-plan", &["pilot-plan", ckpt_s]);
    assert_cli_fails("route-preservation", &["route-preservation", ckpt_s]);
    assert_cli_fails("quant-plan", &["quant-plan", ckpt_s]);
    let _ = fs::remove_dir_all(ckpt);
}

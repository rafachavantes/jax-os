#!/bin/sh
# Jax OS Linux installer. POSIX sh only.
set -eu

LC_ALL=C
export LC_ALL

JAXOS_REPO="${JAXOS_REPO:-rafachavantes/jax-os}"
JAXOS_VERSION="${JAXOS_VERSION:-latest}"
JAXOS_INSTALL_DIR="${JAXOS_INSTALL_DIR:-${HOME}/.local/bin}"

sl_common='(0|[1-9][0-9]*)'
sl_pre='(-(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(\.(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?'
release_tag_re="^v${sl_common}\.${sl_common}\.${sl_common}${sl_pre}\$"
semver_token_re="^v?${sl_common}\.${sl_common}\.${sl_common}${sl_pre}(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?\$"

tmp=""
stage=""
curl_pid=""
head_pid=""
sig=""
resolved_tag=""
http_status=""
http_location=""

cleanup() {
    if [ -n "${curl_pid}" ]; then
        kill "${curl_pid}" 2>/dev/null || true
        wait "${curl_pid}" 2>/dev/null || true
        curl_pid=""
    fi
    if [ -n "${head_pid}" ]; then
        kill "${head_pid}" 2>/dev/null || true
        wait "${head_pid}" 2>/dev/null || true
        head_pid=""
    fi
    if [ -n "${stage}" ]; then
        rm -f "${stage}"
        stage=""
    fi
    if [ -n "${tmp}" ]; then
        rm -rf "${tmp}"
        tmp=""
    fi
}

cleanup_and_exit() {
    trap - EXIT INT TERM
    cleanup
    exit "$1"
}

trap cleanup EXIT
trap 'cleanup_and_exit 130' INT
trap 'cleanup_and_exit 143' TERM

fail() {
    printf 'jaxos installer: %s\n' "$1" >&2
    exit 1
}

launch_curl() {
    sig=""
    trap 'sig=130' INT
    trap 'sig=143' TERM
    curl "$@" >"${fifo}" 2>/dev/null &
    curl_pid=$!
    trap 'cleanup_and_exit 130' INT
    trap 'cleanup_and_exit 143' TERM
    if [ -n "${sig}" ]; then
        cleanup_and_exit "${sig}"
    fi
}

launch_head() {
    sig=""
    trap 'sig=130' INT
    trap 'sig=143' TERM
    head -c "$1" <&8 >>"$2" &
    head_pid=$!
    trap 'cleanup_and_exit 130' INT
    trap 'cleanup_and_exit 143' TERM
    if [ -n "${sig}" ]; then
        cleanup_and_exit "${sig}"
    fi
}

url_authority() {
    rest=${1#*://}
    rest=${rest%%/*}
    rest=${rest%%\?*}
    rest=${rest%%#*}
    printf '%s' "${rest}"
}

url_allowed() {
    case "$1" in
        https://*) u_scheme=https ;;
        http://*) u_scheme=http ;;
        *) return 1 ;;
    esac
    authority=$(url_authority "$1")
    case "${authority}" in
        ""|*@*) return 1 ;;
    esac
    host=${authority%%:*}
    if [ -n "${fixture_origin}" ]; then
        if [ "${u_scheme}://${authority}" = "${fixture_origin}" ]; then
            return 0
        fi
    fi
    [ "${u_scheme}" = "https" ] || return 1
    case "${host}" in
        github.com|objects.githubusercontent.com|release-assets.githubusercontent.com) return 0 ;;
    esac
    return 1
}

is_abs_url() {
    printf '%s\n' "$1" | grep -Eq '^[A-Za-z][A-Za-z0-9+.-]*://'
}

validate_location() {
    loc=$1
    if [ -z "${loc}" ]; then
        fail "redirect-invalid"
    fi
    if printf '%s' "${loc}" | grep -Eq '[[:space:][:cntrl:]]'; then
        fail "redirect-invalid"
    fi
    if is_abs_url "${loc}"; then
        return 0
    fi
    case "${loc}" in
        //*|/*) return 0 ;;
    esac
    rel_path=${loc%%#*}
    rel_path=${rel_path%%\?*}
    first_seg=${rel_path%%/*}
    case "${first_seg}" in
        *:*) fail "redirect-invalid" ;;
    esac
    case "/${rel_path}/" in
        *"/../"*) fail "redirect-invalid" ;;
    esac
}

resolve_location() {
    cur=$1
    loc=$2
    if is_abs_url "${loc}"; then
        resolved=${loc}
    else
        case "${loc}" in
            //*) resolved="${cur%%://*}://${loc#//}" ;;
            /*) resolved="${cur%%://*}://$(url_authority "${cur}")${loc}" ;;
            *)
                base=${cur%%#*}
                base=${base%%\?*}
                rest=${base#*://}
                case "${rest}" in
                    */*) dir=${base%/*} ;;
                    *) dir=${base} ;;
                esac
                resolved="${dir}/${loc}"
                ;;
        esac
    fi
    printf '%s' "${resolved}"
}

strip_url_suffix() {
    value=$1
    value=${value%%#*}
    value=${value%%\?*}
    while [ "${value%/}" != "${value}" ]; do
        value=${value%/}
    done
    printf '%s' "${value}"
}

# http_fetch METHOD URL OUTFILE CAP sets http_status and http_location.
http_fetch() {
    method=$1
    url=$2
    out=$3
    cap=$4

    rm -f "${fifo}" "${chunk}" "${hdr}"
    if [ -n "${out}" ]; then
        rm -f "${out}"
    fi
    mkfifo "${fifo}"
    if [ "${method}" = "HEAD" ]; then
        launch_curl -q -g -sS -N --suppress-connect-headers -I -D - -o /dev/null --max-redirs 0 --connect-timeout 15 --max-time 15 -A "jaxos-installer" "${url}"
    elif [ "${cap}" -gt 65536 ]; then
        launch_curl -q -g -sS -N --suppress-connect-headers -D - --max-redirs 0 --connect-timeout 15 --max-time 120 --speed-limit 1 --speed-time 15 -A "jaxos-installer" "${url}"
    else
        launch_curl -q -g -sS -N --suppress-connect-headers -D - --max-redirs 0 --connect-timeout 15 --max-time 15 -A "jaxos-installer" "${url}"
    fi
    exec 8<"${fifo}"
    launch_head 65537 "${chunk}"
    head_rc=0
    wait "${head_pid}" || head_rc=$?
    head_pid=""
    if [ "${head_rc}" -ne 0 ]; then
        exec 8<&-
        kill "${curl_pid}" 2>/dev/null || true
        wait "${curl_pid}" 2>/dev/null || true
        curl_pid=""
        fail "transport-failure"
    fi

    chunk_size=$(wc -c <"${chunk}")
    if [ "${chunk_size}" -eq 0 ]; then
        exec 8<&-
        curl_rc=0
        wait "${curl_pid}" || curl_rc=$?
        curl_pid=""
        if [ "${curl_rc}" -eq 100 ]; then
            fail "response-too-large"
        fi
        fail "transport-failure"
    fi

    parse=$(LC_ALL=C awk '
        BEGIN { offset = 0; lines = 0; interim = 0; code = ""; found = 0; bad = "" }
        {
            if (found) next
            raw = $0
            len = length(raw)
            if (raw == "" || raw == "\r") {
                if (code == "") { offset += len + 1; next }
                if (code >= 100 && code < 200) {
                    interim++
                    if (interim > 5) { bad = "interim"; found = 1; next }
                    code = ""
                    offset += len + 1
                    next
                }
                print "OK " (offset + len + 1) " " code
                found = 1
                next
            }
            lines++
            if (lines > 256) { bad = "lines"; found = 1; next }
            if (code == "") {
                if (raw ~ /^HTTP\//) {
                    split(raw, parts, " ")
                    code = parts[2]
                    gsub(/\r/, "", code)
                    if (code !~ /^[0-9][0-9][0-9]$/) { bad = "status"; found = 1 }
                }
            }
            offset += len + 1
        }
        END {
            if (bad != "") print "ERR " bad
            else if (!found) print "ERR incomplete"
        }
    ' "${chunk}")

    kind=${parse%% *}
    rest=${parse#* }
    case "${kind}" in
        OK)
            hdr_end=${rest%% *}
            http_status=${rest#* }
            ;;
        ERR)
            case "${rest}" in
                lines|interim)
                    exec 8<&-
                    kill "${curl_pid}" 2>/dev/null || true
                    wait "${curl_pid}" 2>/dev/null || true
                    curl_pid=""
                    fail "response-too-large"
                    ;;
                incomplete)
                    if [ "${chunk_size}" -ge 65537 ]; then
                        exec 8<&-
                        kill "${curl_pid}" 2>/dev/null || true
                        wait "${curl_pid}" 2>/dev/null || true
                        curl_pid=""
                        fail "response-too-large"
                    fi
                    exec 8<&-
                    curl_rc=0
                    wait "${curl_pid}" || curl_rc=$?
                    curl_pid=""
                    if [ "${curl_rc}" -eq 100 ]; then
                        fail "response-too-large"
                    fi
                    fail "transport-failure"
                    ;;
                *)
                    exec 8<&-
                    kill "${curl_pid}" 2>/dev/null || true
                    wait "${curl_pid}" 2>/dev/null || true
                    curl_pid=""
                    fail "invalid-response"
                    ;;
            esac
            ;;
        *)
            exec 8<&-
            kill "${curl_pid}" 2>/dev/null || true
            wait "${curl_pid}" 2>/dev/null || true
            curl_pid=""
            fail "invalid-response"
            ;;
    esac

    if [ "${hdr_end}" -gt 65536 ] 2>/dev/null || [ "${hdr_end}" -lt 1 ] 2>/dev/null; then
        exec 8<&-
        kill "${curl_pid}" 2>/dev/null || true
        wait "${curl_pid}" 2>/dev/null || true
        curl_pid=""
        fail "response-too-large"
    fi

    head -c "${hdr_end}" "${chunk}" >"${hdr}"
    init_body_len=0
    if [ -n "${out}" ]; then
        tail -c "+$((hdr_end + 1))" "${chunk}" >"${out}"
        init_body_len=$(wc -c <"${out}")
    fi

    http_location=$(LC_ALL=C awk '
        BEGIN { has = 0; loc = ""; pending = 0 }
        {
            sub(/\r$/, "", $0)
            if ($0 == "") { pending = 1; next }
            if (pending) { has = 0; loc = ""; pending = 0 }
            low = tolower($0)
            if (low ~ /^location:/) {
                value = substr($0, index($0, ":") + 1)
                sub(/^[ \t]+/, "", value)
                sub(/[ \t]+$/, "", value)
                loc = value
                has = 1
            }
        }
        END { if (has) print loc }
    ' "${hdr}")

    if [ "${method}" = "HEAD" ]; then
        exec 8<&-
        curl_rc=0
        wait "${curl_pid}" || curl_rc=$?
        curl_pid=""
        if [ "${curl_rc}" -ne 0 ]; then
            fail "transport-failure"
        fi
        return 0
    fi

    if [ "${http_status}" != "200" ]; then
        hop_cap=65536
    else
        hop_cap=${cap}
    fi
    if [ "${init_body_len}" -gt "${hop_cap}" ]; then
        exec 8<&-
        kill "${curl_pid}" 2>/dev/null || true
        wait "${curl_pid}" 2>/dev/null || true
        curl_pid=""
        fail "response-too-large"
    fi
    rem=$((hop_cap - init_body_len + 1))
    launch_head "${rem}" "${out}"
    exec 8<&-
    head_rc=0
    wait "${head_pid}" || head_rc=$?
    head_pid=""
    total=$(wc -c <"${out}")
    if [ "${total}" -gt "${hop_cap}" ]; then
        kill "${curl_pid}" 2>/dev/null || true
        wait "${curl_pid}" 2>/dev/null || true
        curl_pid=""
        fail "response-too-large"
    fi
    curl_rc=0
    wait "${curl_pid}" || curl_rc=$?
    curl_pid=""
    if [ "${head_rc}" -ne 0 ] || [ "${curl_rc}" -ne 0 ]; then
        fail "transport-failure"
    fi
}

try_extract_tag() {
    clean=$(strip_url_suffix "$1")
    case "${clean}" in
        "${release_base}/tag/"*)
            tag=${clean#"${release_base}/tag/"}
            case "${tag}" in
                ""|*/*) fail "invalid-release-url" ;;
            esac
            printf '%s\n' "${tag}" | grep -Eq "${release_tag_re}" || fail "invalid-release-url"
            resolved_tag=${tag}
            return 0
            ;;
    esac
    return 1
}

resolve_tag() {
    hops=0
    current="${release_base}/latest"
    while :; do
        url_allowed "${current}" || fail "redirect-blocked"
        http_fetch HEAD "${current}" "" 0
        case "${http_status}" in
            301|302|303|307|308)
                hops=$((hops + 1))
                if [ "${hops}" -gt 5 ]; then
                    fail "redirect-blocked"
                fi
                validate_location "${http_location}"
                current=$(resolve_location "${current}" "${http_location}")
                url_allowed "${current}" || fail "redirect-blocked"
                if try_extract_tag "${current}"; then
                    return 0
                fi
                ;;
            200)
                try_extract_tag "${current}" || fail "invalid-release-url"
                return 0
                ;;
            *)
                clean=$(strip_url_suffix "${current}")
                case "${clean}" in
                    "${release_base}/tag/"*) ;;
                    *) fail "invalid-release-url" ;;
                esac
                fail "http-status"
                ;;
        esac
    done
}

download_asset() {
    current=$1
    out=$2
    cap=$3
    hops=0
    while :; do
        url_allowed "${current}" || fail "redirect-blocked"
        http_fetch GET "${current}" "${out}" "${cap}"
        case "${http_status}" in
            301|302|303|307|308)
                hops=$((hops + 1))
                if [ "${hops}" -gt 5 ]; then
                    fail "redirect-blocked"
                fi
                validate_location "${http_location}"
                current=$(resolve_location "${current}" "${http_location}")
                ;;
            200)
                return 0
                ;;
            *)
                fail "http-status"
                ;;
        esac
    done
}

semver_compare() {
    LC_ALL=C awk -v a="$1" -v b="$2" '
        function cmp_num(x, y) {
            if (length(x) != length(y)) return length(x) < length(y) ? -1 : 1
            if (("x" x) < ("x" y)) return -1
            if (("x" x) > ("x" y)) return 1
            return 0
        }
        function cmp_pre(x, y,   nx, ny, ax, ay, i, xn, yn, c) {
            if (x == "" && y == "") return 0
            if (x == "") return 1
            if (y == "") return -1
            nx = split(x, ax, "[.]")
            ny = split(y, ay, "[.]")
            for (i = 1; i <= nx && i <= ny; i++) {
                xn = (ax[i] ~ /^[0-9]+$/)
                yn = (ay[i] ~ /^[0-9]+$/)
                if (xn && yn) { c = cmp_num(ax[i], ay[i]); if (c != 0) return c }
                else if (xn) return -1
                else if (yn) return 1
                else if (("x" ax[i]) != ("x" ay[i])) return ("x" ax[i]) < ("x" ay[i]) ? -1 : 1
            }
            if (nx < ny) return -1
            if (nx > ny) return 1
            return 0
        }
        function cmp(a, b,   ia, ib, corea, coreb, pa, pb, aa, ab, c, i) {
            sub(/^v/, "", a); sub(/^v/, "", b)
            sub(/\+.*/, "", a); sub(/\+.*/, "", b)
            ia = index(a, "-")
            if (ia > 0) { corea = substr(a, 1, ia - 1); pa = substr(a, ia + 1) } else { corea = a; pa = "" }
            ib = index(b, "-")
            if (ib > 0) { coreb = substr(b, 1, ib - 1); pb = substr(b, ib + 1) } else { coreb = b; pb = "" }
            split(corea, aa, "[.]")
            split(coreb, ab, "[.]")
            for (i = 1; i <= 3; i++) { c = cmp_num(aa[i], ab[i]); if (c != 0) return c }
            return cmp_pre(pa, pb)
        }
        BEGIN { print cmp(a, b) }
    '
}

# --- Step 1: platform -------------------------------------------------------
os_name=$(uname -s 2>/dev/null || true)
if [ "${os_name}" != "Linux" ]; then
    fail "Linux is required (detected ${os_name:-unknown})"
fi
machine=$(uname -m 2>/dev/null || true)
case "${machine}" in
    x86_64|amd64) arch=amd64 ;;
    aarch64|arm64) arch=arm64 ;;
    *) fail "unsupported architecture ${machine:-unknown}" ;;
esac

# --- Step 2/3: version + tools ---------------------------------------------
case "${JAXOS_VERSION}" in
    latest) ;;
    *'
'*) fail "invalid JAXOS_VERSION" ;;
    *)
        if [ -z "${JAXOS_VERSION}" ]; then
            fail "invalid JAXOS_VERSION"
        fi
        printf '%s\n' "${JAXOS_VERSION}" | grep -Eq "${release_tag_re}" || fail "invalid JAXOS_VERSION"
        ;;
esac

for tool in curl flock timeout awk mkfifo head tail wc grep; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        fail "missing required tool: ${tool}"
    fi
done
if command -v sha256sum >/dev/null 2>&1; then
    sha_cmd=sha256sum
elif command -v shasum >/dev/null 2>&1; then
    sha_cmd="shasum -a 256"
else
    fail "missing required tool: sha256sum"
fi

release_base="${JAXOS_RELEASE_BASE_URL:-https://github.com/${JAXOS_REPO}/releases}"
while [ "${release_base%/}" != "${release_base}" ]; do
    release_base=${release_base%/}
done
fixture_origin=""
if [ -n "${JAXOS_RELEASE_BASE_URL:-}" ]; then
    case "${release_base}" in
        https://*|http://*) ;;
        *) fail "invalid JAXOS_RELEASE_BASE_URL" ;;
    esac
    rest=${release_base#*://}
    authority=${rest%%/*}
    case "${authority}" in
        ""|*@*) fail "invalid JAXOS_RELEASE_BASE_URL" ;;
    esac
    fixture_origin="${release_base%%://*}://${authority}"
fi

# --- Step 4: install root validation ---------------------------------------
case "${JAXOS_INSTALL_DIR}" in
    /*) ;;
    *) fail "JAXOS_INSTALL_DIR must be an absolute path" ;;
esac
case "${JAXOS_INSTALL_DIR}/" in
    *"/../"*) fail "JAXOS_INSTALL_DIR must not contain .." ;;
esac
install_dir=${JAXOS_INSTALL_DIR}
while [ "${install_dir%/}" != "${install_dir}" ]; do
    install_dir=${install_dir%/}
done
[ -n "${install_dir}" ] || fail "invalid JAXOS_INSTALL_DIR"

check_install_prefixes() {
    rest=${install_dir}
    prefix=""
    while [ -n "${rest}" ]; do
        rest=${rest#/}
        [ -z "${rest}" ] && break
        component=${rest%%/*}
        if [ "${component}" = "${rest}" ]; then
            rest=""
        else
            rest="/${rest#*/}"
        fi
        prefix="${prefix}/${component}"
        if [ -L "${prefix}" ]; then
            fail "symlink-escape-refused"
        fi
        if [ -e "${prefix}" ] && [ ! -d "${prefix}" ]; then
            fail "invalid JAXOS_INSTALL_DIR"
        fi
    done
}
check_install_prefixes

dest="${install_dir}/jaxos"
lockfile="${install_dir}/.jaxos-update.lock"
check_dest() {
    if [ -L "${dest}" ]; then
        fail "symlink-escape-refused"
    fi
    if [ -d "${dest}" ]; then
        fail "invalid-target"
    fi
    if [ -e "${dest}" ] && [ ! -f "${dest}" ]; then
        fail "invalid-target"
    fi
    if [ -L "${lockfile}" ]; then
        fail "symlink-escape-refused"
    fi
    if [ -e "${lockfile}" ] && [ ! -f "${lockfile}" ]; then
        fail "invalid-target"
    fi
}
check_dest

tmp=$(mktemp -d)
fifo="${tmp}/dl.fifo"
chunk="${tmp}/chunk"
hdr="${tmp}/hdr"

# --- Step 5: resolve release tag once --------------------------------------
if [ "${JAXOS_VERSION}" = "latest" ]; then
    resolve_tag
else
    resolved_tag=${JAXOS_VERSION}
fi

asset="jaxos-linux-${arch}"
download_asset "${release_base}/download/${resolved_tag}/${asset}" "${tmp}/${asset}" 134217728
download_asset "${release_base}/download/${resolved_tag}/checksums.txt" "${tmp}/checksums.txt" 65536

# --- Step 7: verify checksum ------------------------------------------------
expected=""
if ! expected=$(LC_ALL=C awk -v asset="${asset}" '
    { sub(/\r$/, "") }
    $0 ~ /^[ \t]*$/ { next }
    {
        if (NF != 2 || $1 !~ /^[0-9a-f]+$/ || length($1) != 64) { bad = 1; next }
        if ($2 == asset) { count++; digest = $1 }
    }
    END {
        if (bad || count != 1) exit 1
        print digest
    }
' "${tmp}/checksums.txt"); then
    fail "checksum-invalid"
fi
if [ -z "${expected}" ]; then
    fail "checksum-missing"
fi
actual=$(${sha_cmd} "${tmp}/${asset}" | LC_ALL=C awk '{ print $1 }')
if [ "${actual}" != "${expected}" ]; then
    fail "checksum-mismatch"
fi

# --- Step 8: lock + downgrade guard + staging ------------------------------
mkdir -p "${install_dir}"
check_install_prefixes
check_dest
old_umask=$(umask)
umask 077
exec 9>>"${lockfile}"
umask "${old_umask}"
if ! flock -n 9; then
    fail "update-in-progress"
fi

check_dest
if [ "${JAXOS_VERSION}" = "latest" ] && [ -f "${dest}" ] && [ -x "${dest}" ]; then
    probe_rc=0
    probe_file="${tmp}/probe.out"
    timeout -k 2 5 "${dest}" version 9>&- >"${probe_file}" 2>/dev/null || probe_rc=$?
    case "${probe_rc}" in
        0)
            installed=$(LC_ALL=C awk -v re="${semver_token_re}" '
                {
                    line = $0
                    sub(/^[ \t]+/, "", line)
                    sub(/[ \t]+$/, "", line)
                    if (line == "") next
                    n = split(line, tokens, /[ \t]+/)
                    for (i = 1; i <= n; i++) {
                        if (tokens[i] ~ re) { print tokens[i]; exit }
                    }
                    exit
                }
            ' "${probe_file}")
            if [ -n "${installed}" ]; then
                cmp=$(semver_compare "${installed}" "${resolved_tag}")
                if [ "${cmp}" = "1" ]; then
                    fail "downgrade-refused"
                fi
            fi
            ;;
        124|137|143)
            fail "version-probe-failed"
            ;;
        *)
            ;;
    esac
fi

stage=$(mktemp "${install_dir}/.jaxos-install.XXXXXX")
cp "${tmp}/${asset}" "${stage}"
chmod 0755 "${stage}"
mv "${stage}" "${dest}"
stage=""
exec 9>&-

# --- Step 9: report ---------------------------------------------------------
"${dest}" version || true
case ":${PATH}:" in
    *":${install_dir}:"*) ;;
    *) printf 'warning: %s is not in PATH\n' "${install_dir}" >&2 ;;
esac
printf "Run 'jaxos setup' to finish setup.\n"

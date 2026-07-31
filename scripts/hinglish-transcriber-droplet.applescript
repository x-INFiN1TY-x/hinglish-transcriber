-- ─────────────────────────────────────────────────────────────────────────
-- Hinglish Transcriber — macOS drag-and-drop droplet (AppleScript source)
-- ─────────────────────────────────────────────────────────────────────────
-- This recreates the original macOS "Hinglish Transcriber.app": a droplet you
-- drop an audio file onto (or double-click to get a file picker) which then
-- runs the transcription in the background.
--
-- HOW TO BUILD THE .app:
--   1. Make sure the path below points at your clone (see configuration note).
--   2. Open "Script Editor" (macOS built-in).
--   3. Paste this file, then File ▸ Export…  ▸ File Format: "Application".
--   4. Save as "Hinglish Transcriber.app". Drag audio onto it to transcribe.
--
-- CONFIGURATION:
--   By default this assumes you cloned the repo to  ~/hinglish-transcriber .
--   The home folder is resolved natively by AppleScript (NOT via a shell
--   variable), so it is correct regardless of which user runs it.
--   * If you cloned it ELSEWHERE under your home dir, edit REPO_SUBPATH.
--   * If you cloned it OUTSIDE your home dir, set USE_ABSOLUTE to true and put
--     the full path in WRAPPER_ABS.
-- ─────────────────────────────────────────────────────────────────────────

property REPO_SUBPATH : "hinglish-transcriber/scripts/transcribe-wrapper.sh"
property USE_ABSOLUTE : false
property WRAPPER_ABS : "/Users/you/hinglish-transcriber/scripts/transcribe-wrapper.sh"

-- Resolve the absolute path to the wrapper script.
on wrapperPath()
	if USE_ABSOLUTE then
		return WRAPPER_ABS
	else
		return (POSIX path of (path to home folder)) & REPO_SUBPATH
	end if
end wrapperPath

-- Launch the wrapper in the background for a single audio file.
on runWrapper(filePath)
	do shell script (quoted form of wrapperPath()) & " " & quoted form of filePath & " &"
end runWrapper

-- Triggered when files are dropped onto the app icon.
on open theFiles
	repeat with f in theFiles
		runWrapper(POSIX path of f)
	end repeat
end open

-- Triggered when the app is double-clicked (no file dropped).
on run
	set audioFile to choose file with prompt "Choose an audio file to transcribe:" of type {"public.audio", "com.apple.m4a-audio", "public.mp3", "com.microsoft.waveform-audio"}
	runWrapper(POSIX path of audioFile)
end run

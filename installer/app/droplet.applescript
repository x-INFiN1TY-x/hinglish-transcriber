-- Hinglish Transcriber — drop recordings on this app, or open it to choose one.
-- (Built by installer/install.sh; @WRAPPER@ is replaced with the launcher path.)
property wrapperPath : @WRAPPER@

on transcribe(f)
	do shell script quoted form of wrapperPath & " " & quoted form of (POSIX path of f) & " > /dev/null 2>&1 &"
end transcribe

on open theFiles
	repeat with f in theFiles
		transcribe(f)
	end repeat
end open

on run
	set f to choose file with prompt "Choose a recording to transcribe:" of type {"public.audio", "public.movie"}
	transcribe(f)
end run

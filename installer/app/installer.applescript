-- "Install Hinglish Transcriber.app": the double-click installer. The app code
-- travels inside it (Contents/Resources/payload); all the work is done by
-- payload/installer/install.sh, one step at a time, so progress can be shown
-- and any failed step retried. Re-opening it later offers Repair / Uninstall.
property appName : "Hinglish Transcriber"

on sh(cmd)
	return do shell script cmd
end sh

on run
	set payload to POSIX path of (path to resource "payload")
	-- Run via /bin/bash: the payload may be quarantined/translocated after download.
	set installer to "/bin/bash " & quoted form of (payload & "installer/install.sh")
	set logPath to (POSIX path of (path to home folder)) & "Library/Logs/Hinglish Transcriber/install.log"
	set installed to (sh("test -e \"$HOME/Library/Application Support/Hinglish Transcriber/current/.installed\" && echo yes || echo no") is "yes")

	if installed then
		set r to button returned of (display dialog appName & " is already installed." & return & return & "Repair checks every part and fixes anything that is broken. Your recordings and transcripts are never touched." buttons {"Uninstall…", "Cancel", "Repair"} default button "Repair" with title appName)
		if r is "Cancel" then return
		if r is "Uninstall…" then
			set how to button returned of (display dialog "Remove " & appName & " from this Mac?" & return & return & "Your recordings and transcripts stay where they are. \"Remove Everything\" also deletes the 1.6 GB speech model and your settings." buttons {"Cancel", "Remove Everything", "Remove"} default button "Cancel" with icon caution with title appName)
			if how is "Remove Everything" then
				sh(installer & " uninstall --all")
			else
				sh(installer & " uninstall")
			end if
			display dialog appName & " was removed." buttons {"OK"} default button 1 with title appName
			return
		end if
	else
		display dialog "Welcome! This sets up " & appName & " on your Mac." & return & return & "• Turns Hinglish (Hindi + English) recordings into text — privately: nothing ever leaves your Mac." & return & "• Takes about 10–15 minutes (≈ 3 GB of downloads, once)." & return & "• You can keep using your Mac meanwhile." buttons {"Cancel", "Install"} default button "Install" with title appName
	end if

	set vm to "no"
	set vmAnswer to button returned of (display dialog "Also transcribe new Voice Memos automatically? (Includes iPhone recordings that sync to this Mac.)" & return & return & "This needs \"Full Disk Access\" for a small helper app. Only choose Yes if you trust all the software on this Mac — any program could misuse that access through it." & return & return & "Without it, you simply drag recordings into the Hinglish Transcriber folder." buttons {"Yes, set it up", "No thanks"} default button "No thanks" with title appName)
	if vmAnswer is "Yes, set it up" then set vm to "yes"

	set stepLines to paragraphs of sh(installer & " steps")
	sh(installer & " session-begin") -- background repairs stay out until we're done
	try
		runSteps(installer, stepLines, vm, logPath)
	on error errMsg number errNum
		sh(installer & " session-end") -- always: never leave repairs paused
		if errNum is not -128 then display dialog "The installer stopped unexpectedly:" & return & return & errMsg buttons {"OK"} default button 1 with icon stop with title appName
		return
	end try
	sh(installer & " session-end")
	set watchDir to sh(installer & " where")
	sh("open " & quoted form of watchDir)
	display dialog "All set! 🎉" & return & return & "To transcribe a recording, drop it into the \"" & (do shell script "basename " & quoted form of watchDir) & "\" folder that just opened — or onto the " & appName & " app. The transcript opens by itself when it's ready." & return & return & "If anything ever breaks, " & appName & " repairs itself; you can also open this installer again and choose Repair." buttons {"Done"} default button 1 with title appName
end run

on runSteps(installer, stepLines, vm, logPath)
	set progress total steps to (count of stepLines)
	set progress completed steps to 0
	set progress description to "Setting up " & appName & "…"
	repeat with i from 1 to (count of stepLines)
		set AppleScript's text item delimiters to tab
		set stepName to text item 1 of (item i of stepLines)
		set stepTitle to text item 2 of (item i of stepLines)
		set AppleScript's text item delimiters to ""
		set progress additional description to stepTitle & "…"
		repeat
			try
				sh(installer & " step " & stepName & " --voice-memos " & vm)
				exit repeat
			on error errMsg number errNum
				if errNum is -128 then error number -128
				if stepName is "voicememos" then
					display dialog "Voice Memos isn't connected yet:" & return & return & errMsg & return & return & "Everything else works. Turn on Full Disk Access later and open this installer again (Repair)." buttons {"Continue"} default button 1 with title appName
					exit repeat
				end if
				set choice to button returned of (display dialog "Something went wrong — " & stepTitle & ":" & return & return & errMsg & return & return & "\"Try Again\" continues where it stopped; nothing already done is repeated." buttons {"Show Details", "Quit", "Try Again"} default button "Try Again" with icon caution with title appName)
				if choice is "Quit" then error number -128 -- caller ends the session
				if choice is "Show Details" then sh("open -e " & quoted form of logPath)
			end try
		end repeat
		set progress completed steps to i
	end repeat
end runSteps

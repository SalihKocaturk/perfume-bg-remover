; Perfume BG Remover kurulum sihirbazı (Inno Setup 6)
; Derlemek:  ISCC.exe kurulum.iss   ->  cikti\PerfumeBGRemover-Setup-x.y.z.exe
; Yönetici izni istemez, kullanıcının kendi klasörüne kurar. Sihirbaz dili: TR / EN / DE / FR.

#define Ad "Perfume BG Remover"
#define Surum "1.2.0"
#define Exe "PerfumeBGRemover.exe"

[Setup]
; AppId 1.0.0 (Fon Silici) ile aynı: üstüne güncelleme olarak kurulur
AppId={{8C2B6E0A-5F1D-4C7B-9C55-2E7A1F0B6D31}
AppName={#Ad}
AppVersion={#Surum}
AppPublisher={#Ad}
AppPublisherURL=https://github.com/SalihKocaturk/perfume-bg-remover
DefaultDirName={localappdata}\Programs\{#Ad}
DefaultGroupName={#Ad}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=cikti
OutputBaseFilename=PerfumeBGRemover-Setup-{#Surum}
SetupIconFile=ikon.ico
UninstallDisplayIcon={app}\{#Exe}
UninstallDisplayName={#Ad}
Compression=lzma2/normal
SolidCompression=no
LZMANumBlockThreads=8
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DiskSpanning=no
ShowLanguageDialog=auto
; otomatik güncelleme /SILENT çalıştırır: açık uygulamayı kapat
CloseApplications=force
RestartApplications=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "tr"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"

[CustomMessages]
en.Masaustu=Create a desktop shortcut
tr.Masaustu=Masaüstüne kısayol koy
de.Masaustu=Desktop-Verknüpfung erstellen
fr.Masaustu=Créer un raccourci sur le bureau
en.Kisayollar=Shortcuts:
tr.Kisayollar=Kısayollar:
de.Kisayollar=Verknüpfungen:
fr.Kisayollar=Raccourcis :
en.Kaldir=Uninstall {#Ad}
tr.Kaldir={#Ad} kaldır
de.Kaldir={#Ad} deinstallieren
fr.Kaldir=Désinstaller {#Ad}
en.SimdiAc=Open {#Ad} now
tr.SimdiAc={#Ad} uygulamasını şimdi aç
de.SimdiAc={#Ad} jetzt öffnen
fr.SimdiAc=Ouvrir {#Ad} maintenant

[Tasks]
Name: "masaustu"; Description: "{cm:Masaustu}"; GroupDescription: "{cm:Kisayollar}"

[InstallDelete]
; 1.0.0'dan kalanlar (eski ad: Fon Silici)
Type: files; Name: "{app}\FonSilici.exe"
Type: files; Name: "{userdesktop}\Fon Silici.lnk"
Type: filesandordirs; Name: "{userprograms}\Fon Silici"

[Files]
Source: "dist\PerfumeBGRemover\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#Ad}"; Filename: "{app}\{#Exe}"; AppUserModelID: "PerfumeBGRemover.App"
Name: "{group}\{cm:Kaldir}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#Ad}"; Filename: "{app}\{#Exe}"; AppUserModelID: "PerfumeBGRemover.App"; Tasks: masaustu

[Run]
Filename: "{app}\{#Exe}"; Description: "{cm:SimdiAc}"; Flags: nowait postinstall
; skipifsilent YOK: otomatik güncelleme (/SILENT) bitince uygulama yeniden açılsın

[UninstallDelete]
Type: filesandordirs; Name: "{localappdata}\FonSilici\pencere"

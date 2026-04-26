from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer


OUT = Path("tennis_analysis_presentation_speech.pdf")

SECTIONS = [
    ("0:00-0:45", "Problem", "Open Presentation Mode. Start on 1. Problem.", [
        "Good morning sir. My project is an automated tennis video analysis system. The goal is to take a normal tennis match clip and convert it into structured information: court geometry, player detections, ball movement, pose skeletons, shot events, and replayable visual artifacts.",
        "The important point is that this is not only model inference. It is a complete perception pipeline. A raw broadcast video is noisy: players are small, the ball is tiny and often blurred, the camera has perspective distortion, and there are many possible false positives such as spectators, court-side staff, and line markings. So the project is designed as a chain of ML and engineering modules, where each stage produces evidence for the next stage.",
        "The pipeline is modular: RF-DETR for object detection, a ResNet-50 court-keypoint regressor for court geometry, domain-specific exclusion and identity logic, ViTPose for human keypoints, temporal heuristics for shot events, and artifact generation for inspection. I chose this architecture because it is explainable: each output can be traced back to detections, geometry, pose, or temporal motion evidence.",
        "Presentation Mode itself does not rerun inference. It loads saved run data from presentation_data.json, which makes previous analyses reusable for explanation and debugging. That separation is important engineering-wise: expensive GPU or CPU inference happens once, while the presentation remains fast and reproducible.",
    ]),
    ("0:45-1:45", "Court Keypoints", "Click 2. Court Keypoints. Point to the green court keypoints.", [
        "The first important module is court keypoint detection. This gives the system a geometric understanding of the scene. Without this, player and ball locations are just image pixels. With court keypoints, we can map those pixels into tennis-court coordinates.",
        "For this, I trained a court keypoint model using the notebook tennis_court_keypoints_training.ipynb. The model is an ImageNet-pretrained ResNet-50. I used transfer learning because the early and mid-level convolutional features already understand edges, corners, and textures, which are useful for court-line localization. I replaced the final fully connected layer with a regression head that outputs 14 * 2 values, meaning x and y coordinates for 14 court keypoints.",
        "The input image is resized to 224 by 224, normalized using ImageNet mean and standard deviation, and the keypoints are scaled into that resized coordinate space. The model is trained using MSE loss on the flattened keypoint coordinates, with Adam optimizer at learning rate 1e-4, for 20 epochs. MSE is appropriate here because this is direct coordinate regression: the network is penalized according to how far each predicted point is from the labelled point.",
        "At inference, those predicted points are scaled back to the original video resolution. Then I compute a homography from image coordinates to canonical tennis-court coordinates. This is what allows player feet and ball positions to be projected onto the 3D court. The reason for using homography is that the court surface is planar, so a projective transform is a good model for mapping between the image plane and court plane.",
        "This is still a court-plane projection, not full 3D reconstruction, because true ball height cannot be recovered exactly from one monocular broadcast camera. But it is enough to make player movement, court-side assignment, and top-down trajectory visualization much more meaningful than raw pixel coordinates.",
    ]),
    ("1:45-2:40", "Detection", "Click 3. Detection. Point to player bounding boxes.", [
        "The next module is object detection. I use RF-DETR Large to detect three useful object types: person, sports ball, and tennis racket. RF-DETR is a transformer-based detector, so it is well suited for global scene reasoning compared with very local hand-crafted detection rules.",
        "In this stage, I intentionally show bounding boxes only, because this is the raw object-detection output. RF-DETR gives broad visual candidates, and then tennis-specific filtering converts those generic detections into usable evidence. This distinction matters: the detector is generic, while the post-processing is domain-aware.",
        "There are separate thresholds for person and ball detection in the Streamlit sidebar. This is important because the ball is much smaller and harder to detect than the players. The detector first runs with a lower raw threshold, and then the system applies class-specific confidence filtering.",
        "Racket detections are also useful. Even if they are not perfect in every frame, when present they help later during shot-contact reasoning. The engineering decision here is to expose thresholds, RF-DETR resolution, and device settings. Higher resolution can improve tiny-ball detection, but it costs memory and inference time, so the UI makes this tradeoff explicit.",
    ]),
    ("2:40-3:30", "Identity", "Click 4. Identity.", [
        "After detection, the system needs to know which player is which. A common approach would be to use tracking algorithms like SORT, DeepSORT, or ByteTrack. But I made a tennis-specific design decision: for a fixed tennis broadcast camera, identity can often be inferred from court geometry rather than learned re-identification.",
        "In this setup, the two main players usually occupy opposite sides of the court. So instead of adding a heavier tracker and risking ID switches, I use court-side spatial assignment. This makes the identity logic deterministic and easy to explain.",
        "First, exclusion zones remove detections from stands, sidelines, and non-court areas. Then the remaining player candidates are filtered, and the system assigns near and far player identities based on their court position. The bottom-center of the player box is especially important because it approximates the player's feet on the court plane.",
        "This is a domain-driven engineering tradeoff. It is less general than full multi-object tracking, but for this type of tennis footage it is simpler, faster, and more interpretable. It also avoids a common tracker failure: ID switching when players are small, partially occluded, or temporarily missed.",
    ]),
    ("3:30-4:30", "Pose", "Click 5. Pose. If skeleton is visible, point to it.", [
        "The next module is pose estimation. Once I have player boxes, I crop each player independently and pass that crop into ViTPose. I use ViTPose because transformer-based pose models can capture long-range relationships between joints, which is useful for sports motion where limbs may be extended or partially occluded.",
        "ViTPose returns 17 COCO keypoints with confidence scores. These include shoulders, elbows, wrists, hips, knees, and ankles. The keypoints are initially in crop coordinates, so I offset them back into full-frame coordinates. This keeps the model focused on one player at a time while preserving global frame alignment afterward.",
        "The use of pose is important because bounding boxes only tell us where the player is. Pose gives us body structure and biomechanics. In this project, the most important keypoints are the wrists, because they help estimate possible contact moments between player, racket, and ball.",
        "The system is also designed to tolerate pose failures. If a keypoint is missing or has low confidence, the pipeline does not break. Downstream logic uses confidence thresholds and defaults. This matters in tennis footage because players are sometimes small, blurred, or partially occluded, and a robust pipeline should degrade gracefully rather than fail completely.",
    ]),
    ("4:30-5:35", "Shots", "Click 6. Shots. Press Play or scrub through frames. Point to ball trajectory and shot markers.", [
        "Now we move from frame-level perception to temporal understanding. The shot detector looks for evidence that a hit happened.",
        "The system keeps a short history of ball positions. From this, it computes motion signals like speed, acceleration, and trajectory angle change. A shot is likely when the ball trajectory changes near a plausible hitter. This is essentially temporal reasoning over noisy detections.",
        "But trajectory alone is not enough, because ball detections can be noisy and sometimes disappear. So the system combines multiple signals: distance to wrist keypoints, distance to racket boxes, and distance to player bounding boxes. These distances are scaled based on player size so the logic works for both near and far players.",
        "There is also a cooldown mechanism so one hit is not counted multiple times across adjacent frames.",
        "The important idea is interpretability. This is not a black-box event classifier. I can explain why a shot was accepted or rejected: ball motion changed, it was near a player or racket, and it passed the contact gates. For a professor-facing project, this is useful because the decision logic can be inspected and debugged stage by stage.",
    ]),
    ("5:35-6:20", "Outputs", "Click 7. Outputs. Mention history selector if visible.", [
        "The final module is artifact generation. The system saves an annotated video, movement overlay, shot pose cards, summary metrics, and presentation_data.json. This artifact design is deliberate: every expensive inference result is converted into something inspectable and reusable.",
        "The annotated video is useful for visual verification. The movement overlay gives a compact summary of how players moved across the court. Shot frames help inspect specific detected events. And the replay JSON stores sampled detections, ball positions, player boxes, pose keypoints, court homography, shot events, and summary metrics.",
        "This is also why I added presentation history. I do not need to rerun the expensive ML models every time I present. I can select a previous analysis and explain it directly. That makes the project easier to debug, compare, and demonstrate. From an engineering point of view, this separates compute-heavy analysis from lightweight communication.",
    ]),
    ("6:20-7:00", "Possibilities", "Click 8. Possibilities.", [
        "This project is a strong phase one. It already converts raw match video into structured tennis data. Once this base layer is reliable, many advanced features can be built on top because the project already has court coordinates, player identity, pose, ball movement, and event anchors.",
        "For example, proper 3D ball trajectory could be added using stronger camera calibration, multi-frame temporal smoothing, and physics constraints. Stroke classification could be trained using pose windows and shot-contact events as anchors. Shot quality could be estimated from placement, depth, speed proxy, player balance, and contact timing.",
        "There is also scope for player fatigue detection using movement load, recovery time, pose stability, and declining court coverage. Tactically, the system could summarize rally direction, pressure patterns, player positioning tendencies, and whether a player is being pulled out of position.",
        "So my main contribution is not just one model. It is an end-to-end tennis perception architecture where each stage is explainable, inspectable, and extendable. This makes it a solid foundation for a larger tennis intelligence system, where future learned models can be trained on structured outputs from this phase-one pipeline.",
    ]),
]


def escaped(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#6b7672"))
    canvas.drawString(doc.leftMargin, 0.38 * inch, "Tennis Analysis Studio presentation script")
    canvas.drawRightString(A4[0] - doc.rightMargin, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="TitleMain",
    parent=styles["Title"],
    fontName="Helvetica-Bold",
    fontSize=22,
    leading=26,
    textColor=colors.HexColor("#173b2f"),
    spaceAfter=8,
))
styles.add(ParagraphStyle(
    name="Subtitle",
    parent=styles["Normal"],
    fontSize=10.5,
    leading=14,
    textColor=colors.HexColor("#4d5b55"),
    spaceAfter=18,
))
styles.add(ParagraphStyle(
    name="SectionTitle",
    parent=styles["Heading2"],
    fontName="Helvetica-Bold",
    fontSize=14,
    leading=17,
    textColor=colors.HexColor("#173b2f"),
    spaceBefore=10,
    spaceAfter=4,
))
styles.add(ParagraphStyle(
    name="Action",
    parent=styles["Normal"],
    fontName="Helvetica-Bold",
    fontSize=9.5,
    leading=12,
    textColor=colors.HexColor("#7a4a00"),
    backColor=colors.HexColor("#fff3c4"),
    borderPadding=5,
    spaceAfter=7,
))
styles.add(ParagraphStyle(
    name="Body",
    parent=styles["BodyText"],
    fontSize=10.3,
    leading=14.2,
    textColor=colors.HexColor("#1f2d2a"),
    spaceAfter=6,
))

story = [
    Paragraph("7-Minute Presentation Speech", styles["TitleMain"]),
    Paragraph(
        "Tennis Analysis Studio: machine-learning and engineering walkthrough with action cues",
        styles["Subtitle"],
    ),
]

for time_range, title, action, paragraphs in SECTIONS:
    heading = [
        Paragraph(f"{time_range} - {title}", styles["SectionTitle"]),
        Paragraph(f"Action: {escaped(action)}", styles["Action"]),
    ]
    story.append(KeepTogether(heading))
    for paragraph in paragraphs:
        story.append(Paragraph(escaped(paragraph), styles["Body"]))
    story.append(Spacer(1, 0.08 * inch))

doc = SimpleDocTemplate(
    str(OUT),
    pagesize=A4,
    rightMargin=0.62 * inch,
    leftMargin=0.62 * inch,
    topMargin=0.58 * inch,
    bottomMargin=0.62 * inch,
)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT.resolve())

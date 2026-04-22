"""Seed GRE vocabulary data. Expand WORDS and EDGES lists for more coverage."""
import json
from backend.database import get_db

WORDS = [
    ("ebullient","Ebullient","/ɪˈbʌl.i.ənt/","adj",'["Cheerful and full of energy","Enthusiastically excited"]',"Her ebullient personality made every gathering lively.","Praise / Admiration",0.5,4),
    ("exuberant","Exuberant","/ɪɡˈzuː.bər.ənt/","adj",'["Filled with lively energy and excitement"]',"The exuberant crowd cheered wildly at the concert.","Praise / Admiration",0.45,4),
    ("laudable","Laudable","/ˈlɔː.də.bəl/","adj",'["Deserving praise and commendation"]',"Her laudable efforts in the community earned her recognition.","Praise / Admiration",0.4,3),
    ("venerate","Venerate","/ˈven.ə.reɪt/","verb",'["To regard with great respect or reverence"]',"Many cultures venerate their elders for their wisdom.","Praise / Admiration",0.55,3),
    ("extol","Extol","/ɪkˈstoʊl/","verb",'["To praise enthusiastically"]',"The critics extolled the directors latest masterpiece.","Praise / Admiration",0.5,4),
    ("castigate","Castigate","/ˈkæs.tɪ.ɡeɪt/","verb",'["To reprimand severely","To criticize harshly"]',"The manager castigated the team for their poor performance.","Criticism / Blame",0.6,4),
    ("censure","Censure","/ˈsen.ʃər/","verb",'["To express severe disapproval of","An official reprimand"]',"The committee voted to censure the senator for misconduct.","Criticism / Blame",0.5,4),
    ("lambaste","Lambaste","/læmˈbeɪst/","verb",'["To criticize harshly"]',"The reviewer lambasted the novel for its shallow plot.","Criticism / Blame",0.55,3),
    ("deride","Deride","/dɪˈraɪd/","verb",'["To express contempt for; ridicule"]',"Critics derided the plan as impractical and naive.","Criticism / Blame",0.5,4),
    ("disparage","Disparage","/dɪˈspær.ɪdʒ/","verb",'["To regard or represent as being of little worth"]',"She would never disparage a colleague in public.","Criticism / Blame",0.45,5),
    ("arduous","Arduous","/ˈɑːr.dʒu.əs/","adj",'["Involving great difficulty or requiring strenuous effort"]',"The arduous trek through the mountains tested everyone.","Difficulty / Hardship",0.4,5),
    ("onerous","Onerous","/ˈɒn.ər.əs/","adj",'["Involving a great deal of effort or difficulty"]',"The onerous tax regulations burdened small businesses.","Difficulty / Hardship",0.5,4),
    ("laborious","Laborious","/ləˈbɔːr.i.əs/","adj",'["Requiring considerable time and effort"]',"The laborious process of data entry took weeks.","Difficulty / Hardship",0.35,3),
    ("grueling","Grueling","/ˈɡruː.əl.ɪŋ/","adj",'["Extremely tiring and demanding"]',"The grueling marathon pushed runners to their limits.","Difficulty / Hardship",0.4,3),
    ("facile","Facile","/ˈfæs.ɪl/","adj",'["Appearing neat and comprehensive by ignoring complexities","Easily achieved; effortless"]',"His facile explanation overlooked the real issues.","Ease / Simplicity",0.6,4),
    ("effortless","Effortless","/ˈef.ərt.ləs/","adj",'["Requiring no physical or mental exertion"]',"She made the difficult routine look effortless.","Ease / Simplicity",0.3,3),
    ("copious","Copious","/ˈkoʊ.pi.əs/","adj",'["Abundant in supply or quantity"]',"She took copious notes during the lecture.","Abundance / Excess",0.4,4),
    ("profuse","Profuse","/prəˈfjuːs/","adj",'["Plentiful; abundant","Offering profuse apologies"]',"He offered profuse apologies for the mistake.","Abundance / Excess",0.45,3),
    ("plethora","Plethora","/ˈpleθ.ər.ə/","noun",'["An excess of something","A large or excessive amount"]',"There is a plethora of options available.","Abundance / Excess",0.4,5),
    ("surfeit","Surfeit","/ˈsɜːr.fɪt/","noun",'["An excessive amount of something"]',"A surfeit of food was laid out at the feast.","Abundance / Excess",0.6,3),
    ("dearth","Dearth","/dɜːrθ/","noun",'["A scarcity or lack of something"]',"There is a dearth of qualified teachers in rural areas.","Scarcity / Lack",0.45,5),
    ("paucity","Paucity","/ˈpɔː.sə.ti/","noun",'["The presence of something in only small quantities"]',"The paucity of evidence made prosecution impossible.","Scarcity / Lack",0.5,4),
    ("scant","Scant","/skænt/","adj",'["Barely sufficient or adequate"]',"They paid scant attention to the warning signs.","Scarcity / Lack",0.3,3),
    ("meager","Meager","/ˈmiː.ɡər/","adj",'["Lacking in quantity or quality"]',"The meager salary barely covered basic expenses.","Scarcity / Lack",0.35,3),
    ("candor","Candor","/ˈkæn.dɚ/","noun",'["The quality of being open and honest in expression"]',"She appreciated his candor during the discussion.","Honesty / Integrity",0.4,4),
    ("forthright","Forthright","/ˈfɔːrθ.raɪt/","adj",'["Direct and outspoken; straightforward and honest"]',"Her forthright manner impressed the interview panel.","Honesty / Integrity",0.45,3),
    ("probity","Probity","/ˈproʊ.bə.ti/","noun",'["The quality of having strong moral principles; honesty"]',"A leader of unquestioned probity and integrity.","Honesty / Integrity",0.65,3),
    ("veracity","Veracity","/vəˈræs.ə.ti/","noun",'["Conformity to facts; accuracy","Habitual truthfulness"]',"The journalist questioned the veracity of the claims.","Honesty / Integrity",0.5,4),
    ("duplicity","Duplicity","/duːˈplɪs.ə.ti/","noun",'["Deceitfulness; double-dealing"]',"His duplicity was revealed when the truth came out.","Deception / Dishonesty",0.55,3),
    ("chicanery","Chicanery","/ʃɪˈkeɪ.nər.i/","noun",'["The use of trickery to achieve a political or legal purpose"]',"The election was marred by chicanery and fraud.","Deception / Dishonesty",0.65,3),
    ("guile","Guile","/ɡaɪl/","noun",'["Sly or cunning intelligence"]',"He used guile rather than force to get his way.","Deception / Dishonesty",0.5,3),
    ("subterfuge","Subterfuge","/ˈsʌb.tɚ.fjuːdʒ/","noun",'["Deceit used to achieve a goal"]',"They resorted to subterfuge to avoid detection.","Deception / Dishonesty",0.6,3),
    ("audacious","Audacious","/ɔːˈdeɪ.ʃəs/","adj",'["Showing willingness to take bold risks","Showing impudent lack of respect"]',"The audacious plan caught everyone off guard.","Boldness / Courage",0.45,4),
    ("intrepid","Intrepid","/ɪnˈtrep.ɪd/","adj",'["Fearless; adventurous"]',"The intrepid explorer ventured into uncharted territory.","Boldness / Courage",0.4,4),
    ("dauntless","Dauntless","/ˈdɔːnt.ləs/","adj",'["Showing fearlessness and determination"]',"Her dauntless spirit inspired the entire team.","Boldness / Courage",0.5,3),
    ("tenacious","Tenacious","/tɪˈneɪ.ʃəs/","adj",'["Tending to keep a firm hold; persistent"]',"The tenacious journalist uncovered the corruption.","Boldness / Courage",0.4,4),
    ("timorous","Timorous","/ˈtɪm.ər.əs/","adj",'["Showing or suffering from nervousness or lack of confidence"]',"The timorous child hid behind her mother.","Timidity / Fear",0.55,3),
    ("diffident","Diffident","/ˈdɪf.ɪ.dənt/","adj",'["Modest or shy because of a lack of self-confidence"]',"Despite her talent, she remained diffident about performing.","Timidity / Fear",0.5,3),
    ("pusillanimous","Pusillanimous","/ˌpjuː.sɪˈlæn.ɪ.məs/","adj",'["Showing a lack of courage or determination; timid"]',"The pusillanimous response drew widespread criticism.","Timidity / Fear",0.7,3),
    ("trepidation","Trepidation","/ˌtrep.ɪˈdeɪ.ʃən/","noun",'["A feeling of fear or anxiety about something"]',"She approached the stage with great trepidation.","Timidity / Fear",0.45,4),
    ("eloquent","Eloquent","/ˈel.ə.kwənt/","adj",'["Fluent or persuasive in speaking or writing"]',"The eloquent speech moved the audience to tears.","Eloquence / Expression",0.35,4),
    ("articulate","Articulate","/ɑːrˈtɪk.jə.lət/","adj",'["Having or showing the ability to speak fluently and coherently"]',"She was the most articulate speaker at the conference.","Eloquence / Expression",0.3,4),
    ("loquacious","Loquacious","/loʊˈkweɪ.ʃəs/","adj",'["Tending to talk a great deal; talkative"]',"The loquacious host kept guests entertained all evening.","Eloquence / Expression",0.55,3),
    ("verbose","Verbose","/vɜːrˈboʊs/","adj",'["Using more words than needed; wordy"]',"His verbose writing style made simple ideas confusing.","Eloquence / Expression",0.4,3),
    ("abstruse","Abstruse","/æbˈstruːs/","adj",'["Difficult to understand; obscure"]',"The professors abstruse lecture confused most students.","Obscurity / Vagueness",0.6,3),
    ("recondite","Recondite","/ˈrek.ən.daɪt/","adj",'["Little known; abstruse"]',"The recondite subject attracted only specialist scholars.","Obscurity / Vagueness",0.7,2),
    ("esoteric","Esoteric","/ˌes.əˈter.ɪk/","adj",'["Intended for a small number of people with specialized knowledge"]',"The esoteric text was incomprehensible to outsiders.","Obscurity / Vagueness",0.55,4),
    ("enigmatic","Enigmatic","/ˌen.ɪɡˈmæt.ɪk/","adj",'["Difficult to interpret or understand; mysterious"]',"The enigmatic smile of the Mona Lisa fascinates millions.","Obscurity / Vagueness",0.45,4),
    ("bellicose","Bellicose","/ˈbel.ɪ.koʊs/","adj",'["Demonstrating aggression and willingness to fight"]',"The bellicose rhetoric raised fears of conflict.","Hostility / Anger",0.55,3),
    ("pugnacious","Pugnacious","/pʌɡˈneɪ.ʃəs/","adj",'["Eager or quick to argue, quarrel, or fight"]',"The pugnacious debater never backed down from a challenge.","Hostility / Anger",0.55,3),
    ("truculent","Truculent","/ˈtrʌk.jə.lənt/","adj",'["Eager to fight; aggressively defiant"]',"His truculent attitude made cooperation impossible.","Hostility / Anger",0.6,3),
    ("acrimonious","Acrimonious","/ˌæk.rɪˈmoʊ.ni.əs/","adj",'["Angry and bitter in tone"]',"The acrimonious divorce proceedings lasted for years.","Hostility / Anger",0.5,3),
    ("magnanimous","Magnanimous","/mæɡˈnæn.ɪ.məs/","adj",'["Generous or forgiving, especially toward a rival"]',"The magnanimous winner congratulated every competitor.","Kindness / Generosity",0.5,4),
    ("benevolent","Benevolent","/bəˈnev.əl.ənt/","adj",'["Well-meaning and kindly"]',"The benevolent donor funded scholarships for decades.","Kindness / Generosity",0.35,4),
    ("altruistic","Altruistic","/ˌæl.truˈɪs.tɪk/","adj",'["Showing unselfish concern for the welfare of others"]',"Her altruistic work with refugees inspired the community.","Kindness / Generosity",0.4,4),
    ("philanthropic","Philanthropic","/ˌfɪl.ənˈθrɒp.ɪk/","adj",'["Seeking to promote the welfare of others; generous"]',"His philanthropic endeavors transformed the city.","Kindness / Generosity",0.4,3),
    ("ephemeral","Ephemeral","/ɪˈfem.ər.əl/","adj",'["Lasting for a very short time"]',"Fame on social media is often ephemeral.","Change / Transformation",0.4,5),
    ("transient","Transient","/ˈtræn.zi.ənt/","adj",'["Lasting only for a short time; impermanent"]',"The transient nature of youth makes it precious.","Change / Transformation",0.35,4),
    ("immutable","Immutable","/ɪˈmjuː.tə.bəl/","adj",'["Unchanging over time; unable to be changed"]',"The laws of physics are considered immutable.","Change / Transformation",0.5,3),
    ("mercurial","Mercurial","/mɜːrˈkjʊr.i.əl/","adj",'["Subject to sudden unpredictable changes of mood"]',"Her mercurial temperament made her difficult to work with.","Change / Transformation",0.55,4),
]

EDGES = [
    ("ebullient","exuberant",0.9,"synonym"),("ebullient","laudable",0.5,"synonym"),
    ("exuberant","laudable",0.5,"synonym"),("venerate","extol",0.8,"synonym"),
    ("laudable","extol",0.7,"synonym"),("venerate","laudable",0.6,"synonym"),
    ("castigate","censure",0.85,"synonym"),("castigate","lambaste",0.9,"synonym"),
    ("censure","lambaste",0.8,"synonym"),("deride","disparage",0.85,"synonym"),
    ("censure","deride",0.7,"synonym"),("disparage","lambaste",0.7,"synonym"),
    ("extol","disparage",0.8,"antonym"),("laudable","castigate",0.7,"antonym"),
    ("arduous","onerous",0.9,"synonym"),("arduous","laborious",0.85,"synonym"),
    ("arduous","grueling",0.9,"synonym"),("onerous","laborious",0.85,"synonym"),
    ("onerous","grueling",0.8,"synonym"),("laborious","grueling",0.85,"synonym"),
    ("arduous","facile",0.8,"antonym"),("arduous","effortless",0.8,"antonym"),
    ("facile","effortless",0.7,"synonym"),
    ("copious","profuse",0.85,"synonym"),("copious","plethora",0.8,"synonym"),
    ("copious","surfeit",0.75,"synonym"),("profuse","plethora",0.8,"synonym"),
    ("plethora","surfeit",0.85,"synonym"),("profuse","surfeit",0.75,"synonym"),
    ("dearth","paucity",0.9,"synonym"),("dearth","scant",0.7,"synonym"),
    ("dearth","meager",0.7,"synonym"),("paucity","scant",0.75,"synonym"),
    ("paucity","meager",0.75,"synonym"),("scant","meager",0.8,"synonym"),
    ("copious","dearth",0.85,"antonym"),("plethora","paucity",0.85,"antonym"),
    ("candor","forthright",0.8,"synonym"),("candor","probity",0.75,"synonym"),
    ("candor","veracity",0.85,"synonym"),("forthright","veracity",0.7,"synonym"),
    ("probity","veracity",0.8,"synonym"),("forthright","probity",0.7,"synonym"),
    ("duplicity","chicanery",0.85,"synonym"),("duplicity","guile",0.8,"synonym"),
    ("duplicity","subterfuge",0.85,"synonym"),("chicanery","guile",0.75,"synonym"),
    ("chicanery","subterfuge",0.85,"synonym"),("guile","subterfuge",0.8,"synonym"),
    ("candor","duplicity",0.9,"antonym"),("veracity","guile",0.8,"antonym"),
    ("audacious","intrepid",0.85,"synonym"),("audacious","dauntless",0.85,"synonym"),
    ("audacious","tenacious",0.7,"synonym"),("intrepid","dauntless",0.9,"synonym"),
    ("intrepid","tenacious",0.75,"synonym"),("dauntless","tenacious",0.75,"synonym"),
    ("timorous","diffident",0.85,"synonym"),("timorous","pusillanimous",0.9,"synonym"),
    ("timorous","trepidation",0.7,"synonym"),("diffident","pusillanimous",0.8,"synonym"),
    ("diffident","trepidation",0.7,"synonym"),("pusillanimous","trepidation",0.7,"synonym"),
    ("audacious","timorous",0.9,"antonym"),("intrepid","pusillanimous",0.9,"antonym"),
    ("eloquent","articulate",0.9,"synonym"),("eloquent","loquacious",0.6,"synonym"),
    ("articulate","loquacious",0.5,"synonym"),("loquacious","verbose",0.7,"synonym"),
    ("abstruse","recondite",0.9,"synonym"),("abstruse","esoteric",0.85,"synonym"),
    ("abstruse","enigmatic",0.7,"synonym"),("recondite","esoteric",0.85,"synonym"),
    ("esoteric","enigmatic",0.7,"synonym"),("recondite","enigmatic",0.65,"synonym"),
    ("eloquent","abstruse",0.7,"antonym"),
    ("bellicose","pugnacious",0.9,"synonym"),("bellicose","truculent",0.85,"synonym"),
    ("bellicose","acrimonious",0.7,"synonym"),("pugnacious","truculent",0.9,"synonym"),
    ("pugnacious","acrimonious",0.7,"synonym"),("truculent","acrimonious",0.75,"synonym"),
    ("magnanimous","benevolent",0.85,"synonym"),("magnanimous","altruistic",0.8,"synonym"),
    ("magnanimous","philanthropic",0.75,"synonym"),("benevolent","altruistic",0.85,"synonym"),
    ("benevolent","philanthropic",0.8,"synonym"),("altruistic","philanthropic",0.85,"synonym"),
    ("bellicose","magnanimous",0.8,"antonym"),("pugnacious","benevolent",0.8,"antonym"),
    ("ephemeral","transient",0.9,"synonym"),("ephemeral","mercurial",0.6,"synonym"),
    ("transient","mercurial",0.5,"synonym"),("immutable","ephemeral",0.85,"antonym"),
    ("immutable","transient",0.85,"antonym"),
]

def seed():
    with get_db() as conn:
        for w in WORDS:
            conn.execute(
                "INSERT OR IGNORE INTO words (id,word,phonetic,part_of_speech,definitions,example_sentence,cluster,difficulty,frequency) VALUES (?,?,?,?,?,?,?,?,?)", w
            )
        for e in EDGES:
            conn.execute(
                "INSERT OR IGNORE INTO word_edges (source_id,target_id,weight,relation) VALUES (?,?,?,?)", e
            )
        conn.execute(
            "INSERT OR IGNORE INTO user_stats (user_id,total_xp,level,current_streak,longest_streak,daily_goal) VALUES ('default',0,1,0,0,20)"
        )
    print(f"Seeded {len(WORDS)} words and {len(EDGES)} edges")

if __name__ == "__main__":
    from backend.database import init_db
    init_db()
    seed()
